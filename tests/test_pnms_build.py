"""Artifact identity, immutable handoff and failure behavior at stage boundaries."""

from contextlib import nullcontext
import os
from pathlib import Path, PureWindowsPath
import shutil
import sys
import venv

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "application-cli/src"))
from pnms_app import build  # noqa: E402
from pnms_app.common import file_identity, read_json, write_json  # noqa: E402
from pnms_app.model import build_models as build_model_projects  # noqa: E402
from pnms_app.native import (  # noqa: E402
    build_workflow as compile_native_workflow,
    run_bundle as run_native_bundle,
)
from test_pnms_native import sdk  # noqa: E402, F401


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    from pnms_app import model, native

    app = tmp_path / "app"
    app.mkdir()
    (app / "pnms.yaml").write_text("app")
    (app / "model").mkdir()
    write_json(app / "model/model-build.json", {"format_version": 2})
    write_json(
        app / "fixtures/self-test.json",
        {
            "primary": {
                "inputs": {"input": [1, 2]},
                "expected_outputs": {"output": [3, 5]},
                "rtol": 0,
                "atol": 0,
            }
        },
    )
    write_json(
        app / "fixtures/cases.json",
        {
            "schema_version": 1,
            "cases": [
                {
                    "name": "example",
                    "request": {"values": [1, 2]},
                    "expected": {"values": [3, 5]},
                }
            ],
        },
    )
    project = {
        "root": app,
        "name": "app",
        "runtime": "cpp",
        "backend": "aoti",
        "models": {"primary": {"project": app / "model/model-build.json"}},
        "workflow": {"template": "tensor"},
        "build": {"environment": "local"},
        "document": {"runtime": "cpp"},
    }

    def models(project, output, **kwargs):
        root = output / "primary"
        package = root / "model/backends/aoti"
        write_json(
            package / "model.json",
            {
                "format_version": 1,
                "model": {"name": "example", "version": "1"},
                "inputs": [{"name": "input", "dtype": "float32", "shape": [2]}],
                "outputs": [{"name": "output", "dtype": "float32", "shape": [2]}],
                "artifacts": [{"backend": "aoti", "path": "model.pt2"}],
            },
        )
        (package / "model.pt2").write_bytes(b"compiled model exact bytes")
        write_json(root / "build.json", {"status": "complete"})
        return {
            "models": {
                "primary": {
                    "output_root": str(root),
                    "package": str(package),
                    "backend": "aoti",
                    "compilation_source_sha": "a" * 40,
                }
            },
            "environment": {
                "kind": "local",
                "python": sys.executable,
                "sdk_prefix": str(tmp_path / "sdk"),
                "stack": {"torch": "test"},
                "gpu": {
                    "name": "NVIDIA H100 80GB HBM3",
                    "major": 9,
                    "minor": 0,
                    "architecture": "sm90",
                    "driver_version": "570.1",
                },
            },
        }

    def workflow(project, output, **kwargs):
        installed = output / "install"
        (installed / "bin").mkdir(parents=True)
        (installed / "bin/pnms-native-run").write_text("native runner")
        (installed / "lib").mkdir()
        (installed / "lib/libphysicsnemo_workflow.so").write_bytes(b"shared workflow")
        return {
            "install_root": str(installed),
            "runner": str(installed / "bin/pnms-native-run"),
            "library": str(installed / "lib/libphysicsnemo_workflow.so"),
            "loader_environment": {"LD_LIBRARY_PATH": "/selected/lib"},
        }

    monkeypatch.setattr(model, "build_models", models)
    monkeypatch.setattr(native, "build_workflow", workflow)
    monkeypatch.setattr(
        native,
        "run_bundle",
        lambda *args, **kwargs: {
            "result": {"payload": {"values": [3, 5]}},
            "startup_path": "startup.json",
        },
    )
    return project


def test_complete_build_exposes_models_and_seals_relocatable_bundle(prepared):
    result = build.build_application(prepared, repository=ROOT)
    assert result["status"] == "complete"
    root = Path(result["root"])
    package = root / result["models"]["primary"]["package"]
    bundle = root / result["bundle"]
    assert (package / "model.pt2").read_bytes() == (
        bundle / "models/primary/backends/aoti/model.pt2"
    ).read_bytes()
    config = read_json(bundle / "configuration/workflow.json")
    assert config["models"]["primary"]["package_path"] == "models/primary/backends/aoti"
    assert config["models"]["primary"]["self_test"]["expected_outputs"] == {
        "output": [3, 5]
    }
    receipt = build.last_build(prepared)
    assert receipt["build_id"] == result["build_id"]
    assert result["checks"]["http"] == "not_run"
    assert "image" not in result


@pytest.mark.parametrize("setting", ["python", "venv"])
def test_native_build_uses_custom_in_tree_venv_without_snapshotting_it(
    prepared, monkeypatch, setting
):
    from pnms_app import model

    app = prepared["root"]
    selected = app / "model-tools"
    venv.EnvBuilder(symlinks=sys.platform != "win32").create(selected)
    python = selected / (
        "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    )
    option = str(python if setting == "python" else selected)
    prepared["build"][setting] = option
    fixture = Path("fixtures/pyvenv.cfg")
    (app / fixture).write_text("authored fixture")

    original = model.build_models

    def compile_models(project, output, **kwargs):
        assert project["build"][setting] == option
        if setting == "python":
            assert kwargs["python"] == str(python)
        assert python.is_file()
        built = original(project, output, **kwargs)
        built["environment"]["python"] = str(python)
        return built

    monkeypatch.setattr(model, "build_models", compile_models)
    result = build.build_application(prepared, repository=ROOT)

    captured = Path(result["root"]) / "inputs"
    assert result["status"] == "complete"
    assert result["environment"]["python"] == str(python)
    assert not (captured / selected.name).exists()
    assert (captured / fixture).read_text() == "authored fixture"
    assert all(
        Path(item["path"]).parts[0] != selected.name for item in result["inputs"]
    )
    assert (selected / "pyvenv.cfg").is_file()


@pytest.mark.parametrize("selected", ["descriptor", "checkpoint"])
def test_public_native_build_captures_authored_model_inputs_under_builds(
    tmp_path, monkeypatch, capsys, selected
):
    from pnms_app import cli, model

    app = tmp_path / "app"
    repository = ["--repository", str(ROOT)]
    assert cli.main(["init", str(app), "--runtime", "cpp", *repository]) == 0
    project_path = app / "model/model-build.json"
    checkpoint = app / "model/checkpoint.pt"
    descriptor = read_json(project_path)
    if selected == "descriptor":
        relocated = app / "builds/model-build.json"
        relocated.parent.mkdir()
        project_path = project_path.rename(relocated)
        adapter = app / "model" / descriptor["adapter"]
        adapter.rename(relocated.with_name(adapter.name))
        descriptor["checkpoint"] = "../model/checkpoint.pt"
        project = yaml.safe_load((app / "pnms.yaml").read_text())
        project["models"]["primary"]["project"] = "builds/model-build.json"
        write_json(app / "pnms.yaml", project)
    else:
        relocated = app / "model/builds/training-handoff/checkpoint.pt"
        relocated.parent.mkdir(parents=True)
        checkpoint = checkpoint.rename(relocated)
        descriptor["checkpoint"] = "builds/training-handoff/checkpoint.pt"
    write_json(project_path, descriptor)

    assert cli.main(["check", str(app), "--config-only", *repository]) == 0, (
        capsys.readouterr().err
    )
    capsys.readouterr()
    expected = checkpoint.read_bytes()

    def finish_capture(project, output, **kwargs):
        frozen = project["root"]
        assert read_json(frozen / project_path.relative_to(app)) == descriptor
        assert (frozen / checkpoint.relative_to(app)).read_bytes() == expected
        capture = read_json(output.parent / "captures/primary/model-build.json")
        assert Path(capture["checkpoint"]).read_bytes() == expected
        raise ValueError("test reached environment setup with frozen model inputs")

    monkeypatch.setattr(model, "prepare_environment", finish_capture)
    assert cli.main(["build", str(app), *repository]) == 2
    assert "test reached environment setup with frozen model inputs" in (
        capsys.readouterr().err
    )


def test_native_build_prunes_model_builder_attempts(prepared):
    app = prepared["root"]
    stamp = "20261206T180000Z-012345abcdef"
    attempts = [
        app / "model" / output_root / stamp for output_root in ("builds", "out")
    ]
    for attempt in attempts:
        write_json(attempt / "execution.json", {"format_version": 1, "exit_code": 0})
        write_json(attempt / "project/model-build.json", {"format_version": 2})
        (attempt / "model.pt2").write_bytes(b"generated model")
    authored = Path("model/builds/20261206T180000Z-fedcba543210/checkpoint.pt")
    (app / authored).parent.mkdir()
    (app / authored).write_bytes(b"authored checkpoint")

    result = build.build_application(prepared, repository=ROOT)

    frozen = Path(result["root"]) / "inputs"
    assert (frozen / authored).read_bytes() == b"authored checkpoint"
    assert all(not (frozen / attempt.relative_to(app)).exists() for attempt in attempts)


@pytest.mark.parametrize("source_dir", ["native/workflow", "native/builds/workflow"])
def test_native_build_compiles_authored_sources_under_builds(
    prepared,
    sdk,  # noqa: F811
    monkeypatch,
    source_dir,
):
    from pnms_app import cli, model, native

    app = prepared["root"]
    source = app / source_dir
    fixture = ROOT / "native-inference/workflows/runtime/tests/custom"
    shutil.copytree(fixture, source)
    dependency = Path("native/builds/config.hpp")
    header = app / dependency
    header.parent.mkdir(parents=True, exist_ok=True)
    header.write_text("static_assert(true);\n")
    relative_header = Path(os.path.relpath(header, source)).as_posix()
    workflow = source / "workflow.cpp"
    workflow.write_text(f'#include "{relative_header}"\n' + workflow.read_text())
    sibling = Path("native/builds/sibling.hpp")
    (app / sibling).write_text("// Authored header\n")
    excluded = [f"{source_dir}/.ENV.local", f"{source_dir}/.envrc"]
    for name in excluded:
        path = app / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("excluded bytes\n")
    write_json(
        app / "pnms.yaml",
        {
            "schema_version": 1,
            "name": "app",
            "runtime": "cpp",
            "models": {"primary": {"project": "model/model-build.json"}},
            "workflow": {
                "template": "custom",
                "source_dir": source_dir,
                "target": "pnms_test_custom",
                "dependencies": [dependency.as_posix()],
            },
        },
    )
    build_models = model.build_models

    def compile_models(*args, **kwargs):
        # The SDK compile must consume the frozen header even after a live edit.
        header.write_text("static_assert(false);\n")
        result = build_models(*args, **kwargs)
        result["environment"]["sdk_prefix"] = str(sdk)
        return result

    def compile_workflow(*args, **kwargs):
        return compile_native_workflow(*args, **{**kwargs, "backend": "mock"})

    monkeypatch.setattr(model, "build_models", compile_models)
    monkeypatch.setattr(native, "build_workflow", compile_workflow)
    arguments = ["build", str(app), "--repository", str(ROOT)]
    assert cli.execute(cli.parser().parse_args([*arguments, "--plan"]))["status"] == (
        "planned"
    )

    result = cli.execute(cli.parser().parse_args(arguments))

    assert result["status"] == "complete"
    assert Path(result["workflow"]["runner"]).is_file()
    frozen = Path(result["root"]) / "inputs"
    assert (frozen / dependency).read_text() == "static_assert(true);\n"
    assert (frozen / sibling).read_text() == "// Authored header\n"
    assert (frozen / source_dir / "workflow.cpp").is_file()
    assert all(not (frozen / name).exists() for name in excluded)


@pytest.mark.parametrize("entrypoint", ["build", "assemble"])
@pytest.mark.parametrize(
    "alias",
    [
        "absolute",
        "../../victim.dat",
        "lookup/../victim.dat",
        r"..\victim.dat",
        r"\victim.dat",
        r"lookup\victim.dat",
        r"C:\victim.dat",
        r"C:victim.dat",
        r"\\server\share\victim.dat",
        "lookup/.. /victim.dat",
        "lookup./victim.dat",
        "victim.dat:stream",
        "x" * 129,
    ],
)
def test_unsafe_asset_alias_cannot_overwrite_outside_bundle(
    prepared, tmp_path, entrypoint, alias
):
    from pnms_app import bundle

    model_lock = prepared["root"] / "model/model-build.lock.json"
    model_lock.write_bytes(b"original model lock")
    previous = build.build_application(prepared, repository=ROOT)
    protected = {
        path: path.read_bytes()
        for path in (
            prepared["root"] / ".pnms/last-build.json",
            prepared["root"] / "pnms.lock",
            model_lock,
        )
    }
    victim = tmp_path / "victim.dat"
    victim.write_bytes(b"original outside bytes")
    (prepared["root"] / "asset.dat").write_bytes(b"replacement asset bytes")
    prepared["assets"] = {str(victim) if alias == "absolute" else alias: "asset.dat"}

    with pytest.raises(ValueError):
        if entrypoint == "build":
            build.build_application(prepared, repository=ROOT)
        else:
            root = Path(previous["root"])
            models = {
                alias: {
                    **info,
                    "output_root": root / info["output_root"],
                    "package": root / info["package"],
                }
                for alias, info in previous["models"].items()
            }
            bundle.assemble(
                prepared,
                models,
                previous["workflow"],
                tmp_path / "untrusted-bundle",
                repository=ROOT,
                environment=previous["environment"],
                source_sha=previous["source_sha"],
            )

    assert victim.read_bytes() == b"original outside bytes"
    assert {path: path.read_bytes() for path in protected} == protected
    assert build.last_build(prepared)["build_id"] == previous["build_id"]


def test_build_preserves_nested_asset_alias(prepared):
    (prepared["root"] / "asset.dat").write_bytes(b"nested asset bytes")
    (prepared["root"] / "other.dat").write_bytes(b"other asset bytes")
    prepared["assets"] = {
        "lookup/table.dat": "asset.dat",
        "lookup//other.dat": "other.dat",
    }

    result = build.build_application(prepared, repository=ROOT)

    location = Path(result["root"]) / result["bundle"]
    configuration = read_json(location / "configuration/workflow.json")
    assert configuration["assets"] == {
        "lookup/table.dat": "assets/lookup/table.dat",
        "lookup//other.dat": "assets/lookup/other.dat",
    }
    assert (location / "assets/lookup/table.dat").read_bytes() == b"nested asset bytes"
    assert (location / "assets/lookup/other.dat").read_bytes() == b"other asset bytes"


def test_native_build_resolves_relative_sibling_asset_from_authored_root(prepared):
    sibling = prepared["root"].parent / "reference.dat"
    sibling.write_bytes(b"external reference")
    prepared["assets"] = {"reference.dat": "../reference.dat"}

    result = build.build_application(prepared, repository=ROOT)

    sealed = Path(result["root"]) / result["bundle"] / "assets/reference.dat"
    assert sealed.read_bytes() == b"external reference"


@pytest.mark.parametrize(
    "alternate_case", [False, True], ids=["exact", "alternate-case"]
)
def test_native_build_seals_absolute_in_tree_asset_from_snapshot(
    prepared, monkeypatch, alternate_case
):
    from pnms_app import model

    source = prepared["root"] / "reference.dat"
    source.write_bytes(b"captured reference")
    reference = source
    if alternate_case:
        root_alias = source.parent.with_name(source.parent.name.upper())
        if not root_alias.is_dir() or not root_alias.samefile(source.parent):
            pytest.skip("requires a case-insensitive application volume")
        reference = root_alias / source.name
    prepared["assets"] = {"reference.dat": str(reference)}
    build_models = model.build_models

    def build_and_edit_live_asset(project, *args, **kwargs):
        source.write_bytes(b"edited while compiling")
        return build_models(project, *args, **kwargs)

    monkeypatch.setattr(model, "build_models", build_and_edit_live_asset)
    result = build.build_application(prepared, repository=ROOT)

    root = Path(result["root"])
    sealed = root / result["bundle"] / "assets/reference.dat"
    assert source.read_bytes() == b"edited while compiling"
    assert sealed.read_bytes() == (root / "inputs/reference.dat").read_bytes()
    assert sealed.read_bytes() == b"captured reference"


def test_build_rejects_empty_custom_native_asset(prepared):
    prepared["workflow"]["template"] = "custom"
    (prepared["root"] / "empty.dat").touch()
    prepared["assets"] = {"lookup/table.dat": "empty.dat"}

    with pytest.raises(ValueError, match="assets/lookup/table.dat.*positive"):
        build.build_application(prepared, repository=ROOT)

    assert not list((prepared["root"] / ".pnms/builds").glob("*/bundle/inventory.json"))
    assert not (prepared["root"] / ".pnms/last-build.json").exists()


def test_deployment_rejects_previously_sealed_empty_model_asset(prepared, tmp_path):
    from pnms_app import bundle
    from pnms_app.common import digest, inventory

    result = build.build_application(prepared, repository=ROOT)
    location = Path(result["root"]) / result["bundle"]
    (location / "models/primary/backends/aoti/empty.dat").touch()
    files = inventory(location, exclude=("inventory.json",))
    write_json(
        location / "inventory.json",
        {"schema_version": 1, "files": files, "bundle_digest": digest(files)},
    )

    with pytest.raises(ValueError, match="models/primary/.*empty.dat.*positive"):
        bundle.materialize_deployment(
            location,
            tmp_path / "deployment",
            artifact_root=tmp_path / "artifacts",
            input_cache=tmp_path / "inputs",
        )

    assert not (tmp_path / "deployment/deployment.json").exists()


@pytest.mark.parametrize("alias", ["lookup/./table.dat", "lookup//table.dat"])
def test_build_rejects_duplicate_asset_destinations(prepared, alias):
    root = prepared["root"]
    (root / "first.dat").write_bytes(b"first asset bytes")
    (root / "second.dat").write_bytes(b"second asset bytes")
    prepared["assets"] = {"lookup/table.dat": "first.dat", alias: "second.dat"}

    with pytest.raises(ValueError, match="asset alias.*destination"):
        build.build_application(prepared, repository=ROOT)

    assert not list((root / ".pnms/builds").glob("*/bundle"))
    assert not (root / ".pnms/last-build.json").exists()


def test_build_checks_asset_destinations_on_the_bundle_filesystem(prepared):
    root = prepared["root"]
    (root / "first.dat").write_bytes(b"first asset bytes")
    (root / "second.dat").write_bytes(b"second asset bytes")
    aliases = {"lookup/Table.dat": "first.dat", "lookup/table.dat": "second.dat"}
    prepared["assets"] = aliases

    if (root / "FIRST.DAT").exists():
        with pytest.raises(ValueError, match="asset alias.*destination"):
            build.build_application(prepared, repository=ROOT)
        assert not list((root / ".pnms/builds").glob("*/bundle/inventory.json"))
        assert not (root / ".pnms/last-build.json").exists()
    else:
        result = build.build_application(prepared, repository=ROOT)
        location = Path(result["root"]) / result["bundle"]
        for alias, source in aliases.items():
            assert (location / "assets" / alias).read_bytes() == (
                root / source
            ).read_bytes()


@pytest.mark.parametrize(
    ("operations", "message"),
    [
        ({"allowed": "predict", "default": "predict"}, "ingress.operations.allowed"),
        (
            {"allowed": ["predict", " "], "default": "predict"},
            "ingress.operations.allowed",
        ),
        ({"allowed": ["predict"], "default": "unused"}, "ingress.operations.default"),
    ],
)
def test_build_rejects_invalid_operation_contract(prepared, operations, message):
    prepared["ingress"] = {"operations": operations}
    fixtures = prepared["root"] / "fixtures/cases.json"
    cases = read_json(fixtures)
    cases["cases"][0]["operation"] = "predict"
    write_json(fixtures, cases)

    with pytest.raises(ValueError, match=message):
        build.build_application(prepared, repository=ROOT)


@pytest.mark.parametrize("expected", [{}, {"metadata": {}}, None])
def test_build_requires_an_independent_fixture_assertion(
    prepared, monkeypatch, expected
):
    from pnms_app import native

    cases_path = prepared["root"] / "fixtures/cases.json"
    cases = read_json(cases_path)
    case = cases["cases"][0]
    if expected is None:
        del case["expected"]
        case["expected_artifacts"] = {}
    else:
        case["expected"] = expected
    write_json(cases_path, cases)
    monkeypatch.setattr(
        native,
        "run_bundle",
        lambda *args, **kwargs: pytest.fail("unqualified fixture reached the runner"),
    )

    with pytest.raises(
        ValueError, match="requires an expected payload/artifact assertion"
    ):
        build.build_application(prepared, repository=ROOT)
    assert not (prepared["root"] / ".pnms/last-build.json").exists()


@pytest.mark.parametrize("name", [None, ".", "..", "nested/output.bin"])
def test_build_rejects_invalid_artifact_golden_maps(prepared, monkeypatch, name):
    from pnms_app import native

    cases_path = prepared["root"] / "fixtures/cases.json"
    cases = read_json(cases_path)
    cases["cases"][0]["expected_artifacts"] = (
        None if name is None else {name: {"sha256": "a" * 64, "size_bytes": 0}}
    )
    write_json(cases_path, cases)
    monkeypatch.setattr(
        native,
        "run_bundle",
        lambda *args, **kwargs: pytest.fail(
            "invalid artifact golden reached the runner"
        ),
    )

    with pytest.raises(
        ValueError,
        match="expected_artifacts must be an object|invalid expected artifact name",
    ):
        build.build_application(prepared, repository=ROOT)


def test_zero_tolerance_fixture_comparison_preserves_large_integer_values():
    from pnms_app import bundle

    expected = {"values": [2**63]}
    different = {"values": [2**63 + 1]}
    bundle.compare(expected, expected, rtol=0, atol=0)
    bundle.compare(different, expected, rtol=1e-5, atol=0)
    with pytest.raises(ValueError, match=r"values\[0\]: expected .* got"):
        bundle.compare(different, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("has_golden", "corrupt", "expected"),
    [
        (False, False, {"values": [3, 5]}),
        (True, False, {"values": [3, 5]}),
        (True, False, {}),
        (True, False, None),
        (True, True, {}),
    ],
)
def test_build_checks_authored_custom_artifact_bytes(
    prepared, monkeypatch, has_golden, corrupt, expected
):
    from pnms_app import native
    from pnms_app.common import file_identity

    prepared["workflow"]["template"] = "custom"
    golden = prepared["root"] / "fixtures/answer.bin"
    golden.write_bytes(b"independent golden output")
    cases_path = prepared["root"] / "fixtures/cases.json"
    cases = read_json(cases_path)
    case = cases["cases"][0]
    if expected is None:
        del case["expected"]
    else:
        case["expected"] = expected
    if has_golden:
        case["expected_artifacts"] = {"answer.bin": file_identity(golden)}
    write_json(cases_path, cases)

    def run(bundle, request, output, **kwargs):
        output.mkdir(parents=True)
        (output / "answer.bin").write_bytes(
            b"wrong output" if corrupt else golden.read_bytes()
        )
        return {
            "output_dir": str(output),
            "result": {
                "payload": {"values": [3, 5]},
                "artifacts": [{"name": "answer.bin", "path": "answer.bin"}],
            },
        }

    monkeypatch.setattr(native, "run_bundle", run)
    if corrupt:
        with pytest.raises(ValueError, match="artifact.*(identity|golden|differs)"):
            build.build_application(prepared, repository=ROOT)
        assert not (prepared["root"] / ".pnms/last-build.json").exists()
    else:
        assert (
            build.build_application(prepared, repository=ROOT)["checks"]["application"]
            == "passed"
        )


@pytest.mark.parametrize(
    "goldens", ["missing", "partial", "invalid-size", "complete", "corrupt"]
)
def test_build_qualifies_every_raw_tensor_output(prepared, monkeypatch, goldens):
    import struct

    from pnms_app import model, native
    from pnms_app.common import file_identity

    raw_outputs = {"output": ("values", [3, 5]), "secondary": ("other", [10, 20])}
    prepared["workflow"]["tensor_adapter"] = {
        "inputs": {"input": {"request_field": "values", "codec": "json-array-fp32"}},
        "outputs": {
            name: {"response_field": field, "codec": "raw-fp32-le"}
            for name, (field, _values) in raw_outputs.items()
        },
    }
    build_models = model.build_models

    def compile_models(*args, **kwargs):
        built = build_models(*args, **kwargs)
        manifest_path = Path(built["models"]["primary"]["package"]) / "model.json"
        manifest = read_json(manifest_path)
        manifest["outputs"].append(
            {"name": "secondary", "dtype": "float32", "shape": [2]}
        )
        write_json(manifest_path, manifest)
        return built

    cases_path = prepared["root"] / "fixtures/cases.json"
    cases = read_json(cases_path)
    case = cases["cases"][0]
    payload, identities, artifact_bytes = {}, {}, {}
    for name, (field, values) in raw_outputs.items():
        filename = f"{name}.f32"
        data = struct.pack("<2f", *values)
        artifact_bytes[filename] = data
        golden = cases_path.parent / filename
        golden.write_bytes(data)
        identities[filename] = file_identity(golden)
        payload[field] = {
            "artifact": filename,
            "dtype": "float32",
            "shape": [2],
            "byte_order": "little",
            "layout": "contiguous",
            "size_bytes": len(data),
        }
    case["expected"] = payload
    if goldens == "partial":
        case["expected_artifacts"] = {"output.f32": identities["output.f32"]}
    elif goldens != "missing":
        case["expected_artifacts"] = identities
    if goldens == "invalid-size":
        identities["secondary.f32"]["size_bytes"] = float(
            identities["secondary.f32"]["size_bytes"]
        )
    write_json(cases_path, cases)
    executed = []

    def execute(arguments, **_kwargs):
        result = Path(arguments[arguments.index("--output") + 1])
        request = read_json(Path(arguments[arguments.index("--request") + 1]))
        output_dir = Path(request["output_dir"])
        output_dir.mkdir()
        executed.append(result)
        artifacts = []
        for filename, data in artifact_bytes.items():
            if goldens in {"missing", "corrupt"} and filename == "secondary.f32":
                data = struct.pack("<2f", -10, -20)
            (output_dir / filename).write_bytes(data)
            artifacts.append(
                {
                    "name": filename,
                    "path": filename,
                    "media_type": "application/octet-stream",
                }
            )
        write_json(result, {"payload": payload, "artifacts": artifacts})

    monkeypatch.setattr(model, "build_models", compile_models)
    monkeypatch.setattr(native, "run_bundle", run_native_bundle)
    monkeypatch.setattr(native, "_execute", execute)
    if goldens == "complete":
        built = build.build_application(prepared, repository=ROOT)
        assert built["checks"]["application"] == "passed"
        sealed = read_json(Path(built["root"]) / "bundle/fixtures/cases.json")
        assert sealed["cases"][0]["expected_artifacts"] == identities
    else:
        error = {
            "corrupt": "secondary.f32 identity differs from golden output",
            "invalid-size": "requires a SHA256 and unsigned 64-bit byte size",
        }.get(
            goldens,
            "expected_artifacts must cover every raw output",
        )
        with pytest.raises(ValueError, match=error):
            build.build_application(prepared, repository=ROOT)
        assert bool(executed) == (goldens == "corrupt")
        assert not (prepared["root"] / ".pnms/last-build.json").exists()


def test_build_rejects_missing_native_artifact_without_artifact_golden(
    prepared, monkeypatch
):
    from pnms_app import native

    prepared["workflow"]["template"] = "custom"

    def execute(arguments, **_kwargs):
        envelope = read_json(arguments[arguments.index("--request") + 1])
        Path(envelope["output_dir"]).mkdir()
        write_json(
            arguments[arguments.index("--output") + 1],
            {
                "payload": {"values": [3, 5]},
                "artifacts": [
                    {
                        "name": "answer.bin",
                        "path": "answer.bin",
                        "media_type": "application/octet-stream",
                    }
                ],
            },
        )

    monkeypatch.setattr(native, "run_bundle", run_native_bundle)
    monkeypatch.setattr(native, "_execute", execute)
    with pytest.raises(ValueError, match="missing native output artifact.*answer.bin"):
        build.build_application(prepared, repository=ROOT)
    assert not (prepared["root"] / ".pnms/last-build.json").exists()


def test_inventory_uses_case_sensitive_component_order(tmp_path, monkeypatch):
    from pnms_app.common import inventory

    # Simulate Windows Path's case-insensitive comparison on any host.
    monkeypatch.setattr(
        type(tmp_path),
        "__lt__",
        lambda path, other: (
            PureWindowsPath(path.as_posix()) < PureWindowsPath(other.as_posix())
        ),
    )
    for name in ("plugin.yaml", "a-x", "a/z", "a/README.md", "README.md"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)

    assert [record["path"] for record in inventory(tmp_path)] == [
        "README.md",
        "a/README.md",
        "a/z",
        "a-x",
        "plugin.yaml",
    ]


def test_verify_inventory_rejects_duplicate_and_malformed_records(tmp_path):
    from pnms_app.common import AppError, inventory, verify_inventory

    (tmp_path / "plugin.yaml").write_text("plugin")
    (tmp_path / "README.md").write_text("readme")
    files = inventory(tmp_path)
    for records in ([files[0]] * 2, [files[0], {}], [files[0], {"path": []}]):
        with pytest.raises(AppError, match="artifact inventory differs"):
            verify_inventory(tmp_path, records)


@pytest.mark.parametrize(
    "change",
    [
        "bytes",
        pytest.param(
            "execute_bits",
            marks=pytest.mark.skipif(
                os.name != "posix", reason="requires POSIX file permissions"
            ),
        ),
    ],
)
def test_modified_bundle_is_rejected_before_run(prepared, change):
    result = build.build_application(prepared, repository=ROOT)
    assert result["status"] == "complete"
    model = (
        Path(result["root"])
        / result["bundle"]
        / "models/primary/backends/aoti/model.pt2"
    )
    if change == "bytes":
        model.write_bytes(b"corrupt")
    else:
        model.chmod(model.stat().st_mode ^ 0o010)
    with pytest.raises(ValueError, match="inventory|digest|changed"):
        build.last_build(prepared)


def test_source_snapshot_preserves_source_exclusions_and_filters_dotenv_case_variants(
    tmp_path,
):
    from pnms_app.common import inventory, snapshot

    source = tmp_path / "source"
    excluded = [".env", ".env.local", "nested/.ENV", "nested/.Env.local", ".envrc"]
    for relative in [*excluded, "nested/.settings.json"]:
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fake regression data\n")

    snapshot(source, tmp_path / "captured")

    assert [item["path"] for item in inventory(tmp_path / "captured")] == [
        "nested/.settings.json"
    ]
    assert all((source / relative).is_file() for relative in excluded)
    assert set(excluded) <= {item["path"] for item in inventory(source)}


@pytest.mark.parametrize("operation", ["last_build", "package_build"])
@pytest.mark.parametrize("sealed", [False, True])
def test_python_build_handoff_rejects_dotenv_without_mutating_snapshot(
    tmp_path, monkeypatch, operation, sealed
):
    from pnms_app import images
    from pnms_app.common import inventory

    project = {
        "root": tmp_path,
        "name": "app",
        "runtime": "python",
        "serve": {"image": "runtime@sha256:" + "d" * 64},
    }
    root = tmp_path / ".pnms/builds/old-python-build"
    plugin = root / "python/plugin"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("metadata:\n  id: app\n")
    files = inventory(plugin)
    private = plugin / "assets/.env.production"
    private.parent.mkdir()
    private.write_text("PNMS_FAKE_CREDENTIAL=old-receipt-regression-sentinel\n")
    result = {
        "build_id": root.name,
        "status": "complete",
        "runtime": "python",
        "name": "app",
        "source_sha": "a" * 40,
        "python": {
            "plugin_root": "python/plugin",
            "files": inventory(plugin) if sealed else files,
        },
    }
    receipt = root / "build.json"
    write_json(receipt, result)
    build.publish(project, root)
    original_receipt = receipt.read_bytes()
    original = inventory(plugin)
    monkeypatch.setattr(images, "source_context", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        images.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("Docker ran for an unsafe snapshot"),
    )

    with pytest.raises(ValueError, match=r"\.env|inventory differs"):
        if operation == "last_build":
            build.last_build(project)
        else:
            build.package_build(
                receipt,
                project=project,
                repository=ROOT,
                image="registry/app:0.1",
                push=True,
            )

    assert receipt.read_bytes() == original_receipt
    assert inventory(plugin) == original
    assert not (tmp_path / ".pnms/last-image.json").exists()


def test_bundle_and_deployment_preserve_per_alias_compilation_sources(
    prepared, monkeypatch, tmp_path
):
    from pnms_app import bundle, model

    monkeypatch.setenv("PNMS_SOURCE_SHA", "b" * 40)
    original = model.build_models

    def cached_models(*args, **kwargs):
        result = original(*args, **kwargs)
        result["models"]["primary"]["reused"] = True
        result["models"]["secondary"] = {
            **result["models"]["primary"],
            "compilation_source_sha": "c" * 40,
        }
        return result

    self_test = prepared["root"] / "fixtures/self-test.json"
    fixtures = read_json(self_test)
    fixtures["secondary"] = fixtures["primary"]
    write_json(self_test, fixtures)
    monkeypatch.setattr(model, "build_models", cached_models)
    result = build.build_application(prepared, repository=ROOT)
    location = Path(result["root"]) / result["bundle"]
    expected = {"primary": "a" * 40, "secondary": "c" * 40}
    assert result["source_sha"] == "b" * 40
    assert {
        alias: info.get("compilation_source_sha")
        for alias, info in result["models"].items()
    } == expected
    descriptor = read_json(location / "bundle.json")
    assert descriptor["source_sha"] == "b" * 40
    assert descriptor.get("model_build_sources") == expected
    deployed = bundle.materialize_deployment(
        location,
        tmp_path / "deployment",
        artifact_root=tmp_path / "artifacts",
        input_cache=tmp_path / "inputs",
    )
    assert deployed["model_build_sources"] == expected


def test_unproven_model_origin_cannot_enter_a_new_bundle(prepared, monkeypatch):
    from pnms_app import model

    original = model.build_models

    def unproven(*args, **kwargs):
        result = original(*args, **kwargs)
        result["models"]["primary"].pop("compilation_source_sha")
        return result

    monkeypatch.setattr(model, "build_models", unproven)
    with pytest.raises(ValueError, match="compilation source|rebuild"):
        build.build_application(prepared, repository=ROOT)


def test_legacy_bundle_without_model_origins_requires_rebuild(prepared, tmp_path):
    from pnms_app import bundle
    from pnms_app.common import digest, inventory

    result = build.build_application(prepared, repository=ROOT)
    location = Path(result["root"]) / result["bundle"]
    descriptor = read_json(location / "bundle.json")
    descriptor.pop("model_build_sources", None)
    write_json(location / "bundle.json", descriptor)
    files = inventory(location, exclude=("inventory.json",))
    write_json(
        location / "inventory.json",
        {"schema_version": 1, "files": files, "bundle_digest": digest(files)},
    )
    with pytest.raises(ValueError, match="compilation source|rebuild"):
        bundle.materialize_deployment(
            location,
            tmp_path / "deployment",
            artifact_root=tmp_path / "artifacts",
            input_cache=tmp_path / "inputs",
        )


def test_failed_workflow_retains_models_and_prior_success_pointer(
    prepared, monkeypatch
):
    from pnms_app import native

    previous = build.build_application(prepared, repository=ROOT)
    assert previous["status"] == "complete"

    def fails(*args, **kwargs):
        raise RuntimeError("compile custom failed")

    monkeypatch.setattr(native, "build_workflow", fails)
    with pytest.raises(RuntimeError, match="compile custom failed"):
        build.build_application(prepared, repository=ROOT)
    assert build.last_build(prepared)["build_id"] == previous["build_id"]
    failed = [
        read_json(path)
        for path in (prepared["root"] / ".pnms/builds").glob("*/build.json")
        if read_json(path)["status"] == "failed"
    ]
    assert len(failed) == 1
    assert failed[0]["models"]["primary"]["package"]
    assert failed[0]["checks"]["application"] == "not_run"


def test_independent_fixture_mismatch_prevents_success(prepared, monkeypatch):
    from pnms_app import native

    monkeypatch.setattr(
        native,
        "run_bundle",
        lambda *a, **kw: {"result": {"payload": {"values": [3, 999]}}},
    )
    with pytest.raises(ValueError, match="fixture|expected|parity"):
        build.build_application(prepared, repository=ROOT)
    assert not (prepared["root"] / ".pnms/last-build.json").exists()


@pytest.mark.parametrize("publish_result", [True, False])
def test_native_fixture_cannot_complete_build_with_changed_asset(
    prepared, monkeypatch, publish_result
):
    from pnms_app import native

    prepared["workflow"]["template"] = "custom"
    prepared["assets"] = {"table.dat": "source.dat"}
    app = prepared["root"]
    source = app / "source.dat"
    source.write_bytes(b"qualified asset")
    previous = build.build_application(prepared, repository=ROOT)
    state = app / ".pnms"
    paths = [app / "pnms.lock", state / "last-build.json"]
    protected = {path: path.read_bytes() for path in paths}

    def execute(arguments, **kwargs):
        config = read_json(arguments[arguments.index("--config") + 1])
        Path(config["assets"]["table.dat"]).write_bytes(b"changed during qualification")
        write_json(
            arguments[arguments.index("--output") + 1],
            {"payload": {"values": [3, 5]}, "artifacts": []},
        )

    monkeypatch.setattr(native, "run_bundle", run_native_bundle)
    monkeypatch.setattr(native, "_execute", execute)

    with pytest.raises(ValueError, match="artifact inventory differs"):
        build.build_application(
            prepared, repository=ROOT, publish_result=publish_result
        )

    assert {path: path.read_bytes() for path in paths} == protected
    assert source.read_bytes() == b"qualified asset"
    assert build.last_build(prepared)["build_id"] == previous["build_id"]
    [failed] = [
        read_json(path)
        for path in (state / "builds").glob("*/build.json")
        if path.parent.name != previous["build_id"]
    ]
    assert failed["status"] == "failed"
    assert failed["checks"]["application"] == "passed"


@pytest.mark.parametrize("publish_result", [True, False])
def test_native_build_checks_bundle_after_image_staging(
    prepared, monkeypatch, publish_result
):
    from pnms_app import images, source

    app = prepared["root"]
    (app / "source.dat").write_bytes(b"qualified asset")
    prepared["assets"] = {"table.dat": "source.dat"}

    def stage(_project, result, *, root, **kwargs):
        build.verify_build_artifact(root, result)
        (root / "bundle/assets/table.dat").write_bytes(b"changed during staging")
        return nullcontext(
            images._StagedImage(
                {}, lambda: pytest.fail("image promotion ran for a bad build")
            )
        )

    monkeypatch.setattr(
        source, "verify_producer", lambda _, sha: {"kind": "git", "source_sha": sha}
    )
    monkeypatch.setattr(images, "staged_image", stage)
    with pytest.raises(ValueError, match="artifact inventory differs"):
        build.build_application(
            prepared,
            repository=ROOT,
            image="app:release",
            push=True,
            publish_result=publish_result,
        )

    assert not (app / "pnms.lock").exists()
    assert not (app / ".pnms/last-build.json").exists()
    assert not (app / ".pnms/last-image.json").exists()


@pytest.mark.parametrize("template", ["tensor", "custom"])
@pytest.mark.parametrize("field", [None, "artifacts", "native", "output_path"])
def test_build_qualifies_native_http_payload_through_run(
    prepared, monkeypatch, template, field
):
    from pnms_app import native

    prepared["workflow"]["template"] = template
    payload = {"values": [3, 5], "details": {"native": "nested value"}}
    if field is not None and template == "tensor":
        prepared["workflow"]["tensor_adapter"] = {
            "inputs": {
                "input": {"request_field": "values", "codec": "json-array-fp32"}
            },
            "outputs": {
                "output": {"response_field": field, "codec": "json-array-fp32"}
            },
        }
        payload[field] = payload.pop("values")
    elif field is not None:
        payload[field] = "custom value"
    cases_path = prepared["root"] / "fixtures/cases.json"
    cases = read_json(cases_path)
    cases["cases"][0]["expected"] = payload
    write_json(cases_path, cases)

    def execute(arguments, **kwargs):
        write_json(
            arguments[arguments.index("--output") + 1],
            {"payload": payload, "artifacts": []},
        )

    monkeypatch.setattr(native, "run_bundle", run_native_bundle)
    monkeypatch.setattr(native, "_execute", execute)

    if field is None:
        result = build.build_application(prepared, repository=ROOT)
        assert result["checks"]["application"] == "passed"
    else:
        with pytest.raises(ValueError, match="reserved response fields"):
            build.build_application(prepared, repository=ROOT)
        assert not (prepared["root"] / ".pnms/last-build.json").exists()


@pytest.mark.parametrize(
    "expected,actual",
    [(True, True), (False, False), (True, 1), (True, 1.0), (False, 0), (False, 0.0)],
)
def test_independent_fixture_requires_nested_boolean_values(
    prepared, monkeypatch, expected, actual
):
    from pnms_app import native

    fixtures = prepared["root"] / "fixtures/cases.json"
    cases = read_json(fixtures)
    cases["cases"][0]["expected"]["flags"] = [{"enabled": expected}]
    write_json(fixtures, cases)
    payload = {
        "values": [3.000001, 5],
        "flags": [{"enabled": actual, "extra": True}],
    }
    monkeypatch.setattr(
        native, "run_bundle", lambda *a, **kw: {"result": {"payload": payload}}
    )

    if type(actual) is bool:
        result = build.build_application(prepared, repository=ROOT)
        assert result["checks"]["application"] == "passed"
    else:
        with pytest.raises(ValueError, match=r"fixture example\.flags\[0\]\.enabled"):
            build.build_application(prepared, repository=ROOT)
        assert not (prepared["root"] / ".pnms/last-build.json").exists()


def test_build_freezes_application_inputs_before_model_compilation(
    prepared, monkeypatch
):
    from pnms_app import model

    original = model.build_models

    def change_inputs(*args, **kwargs):
        write_json(
            prepared["root"] / "fixtures/cases.json",
            {
                "schema_version": 1,
                "cases": [
                    {
                        "name": "changed",
                        "request": {"values": [1, 2]},
                        "expected": {"values": [999, 999]},
                    }
                ],
            },
        )
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "build_models", change_inputs)
    result = build.build_application(prepared, repository=ROOT)
    assert result["status"] == "complete"
    cases = read_json(Path(result["root"]) / "bundle/fixtures/cases.json")
    assert cases["cases"][0]["name"] == "example"


@pytest.mark.parametrize("recipe", [False, True], ids=["direct", "legacy-recipe"])
def test_build_compiles_model_from_app_snapshot(
    prepared, tmp_path, monkeypatch, recipe
):
    from pnms_app import model

    authored = prepared["root"]
    project_path = prepared["models"]["primary"]["project"]
    source = project_path.parent / "recipe" if recipe else project_path.parent
    source.mkdir(exist_ok=True)
    weights = source / "weights.pt"
    config = source / "config.json"
    adapter = source / "adapter.py"
    external = tmp_path / "external.dat"
    external.write_bytes(b"external input")
    external_paths = {
        "relative": os.path.relpath(external, source),
        "absolute": str(external),
    }
    empty_source = source / "empty"
    if recipe:
        recipe_path = source / "recipe.json"
        write_json(
            recipe_path,
            {
                "format_version": 1,
                "checkpoint": {"path": str(weights)},
                "config": {"path": config.name},
                "assets": {
                    name: {"path": path} for name, path in external_paths.items()
                },
            },
        )
        write_json(
            project_path,
            {"format_version": 1, "recipe": str(recipe_path)},
        )
    else:
        write_json(
            project_path,
            {
                "format_version": 2,
                "adapter": adapter.name,
                "source": [empty_source.name],
                "checkpoint": str(weights),
                "config": config.name,
                "assets": external_paths,
            },
        )
    frozen_files = {
        project_path: project_path.read_bytes(),
        weights: b"snapshot weights",
        config: b'{"scale": 2}',
        adapter: b"def create_model(config): pass\n",
    }
    if recipe:
        frozen_files[recipe_path] = recipe_path.read_bytes()

    # Reuse the fixture's package and environment while exercising the real
    # Model Builder capture and cache before invoking the fake compiler.
    fake = model.build_models(prepared, tmp_path / "compiled")
    packaged = Path(fake["models"]["primary"]["package"])
    model_builds = []

    def compile(command, *args, **kwargs):
        captured = Path(command[3])
        document = read_json(captured)
        if recipe:
            captured = Path(document["recipe"])
            document = read_json(captured)
            checkpoint = document["checkpoint"]["path"]
            configuration = document["config"]["path"]
            assets = [item["path"] for item in document["assets"].values()]
        else:
            checkpoint, configuration = document["checkpoint"], document["config"]
            assets = document["assets"].values()
            assert (captured.parent / empty_source.name).is_dir()
        assert Path(checkpoint).read_bytes() == frozen_files[weights]
        assert Path(configuration).read_bytes() == frozen_files[config]
        assert captured.with_name(adapter.name).read_bytes() == frozen_files[adapter]
        assert all(Path(path).read_bytes() == b"external input" for path in assets)
        destination = Path(command[command.index("--output") + 1]) / "model"
        shutil.copytree(packaged, destination / "backends/aoti")
        write_json(
            destination / "model-release.json",
            {"variants": {"aoti": {"package": "backends/aoti"}}},
        )
        model_builds.append(destination)
        return {
            "schema_version": 1,
            "status": "complete",
            "artifacts": {"package": str(destination)},
        }

    create_snapshot = build.snapshot

    def edit_around_snapshot(authored_root, destination, **kwargs):
        for path, contents in frozen_files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
        if not recipe:
            empty_source.mkdir()
        files = create_snapshot(authored_root, destination, **kwargs)
        if recipe:
            for path in frozen_files:
                path.write_bytes(b"live edit")
        else:
            shutil.rmtree(project_path.parent)
        return files

    monkeypatch.setattr(build, "snapshot", edit_around_snapshot)
    monkeypatch.setattr(model, "build_models", build_model_projects)
    monkeypatch.setattr(
        model,
        "prepare_environment",
        lambda *a, **kw: {**fake["environment"], "process_env": {}},
    )
    monkeypatch.setattr(
        model, "_aoti_compiler_identity", lambda *a: {"version": "fixture-cxx"}
    )
    monkeypatch.setattr(model, "_json_command", compile)

    for path, contents in frozen_files.items():
        path.write_bytes(contents)
    config.write_bytes(b'{"scale": 1}')
    first = build.build_application(prepared, repository=ROOT, publish_result=False)
    second = build.build_application(prepared, repository=ROOT, publish_result=False)
    assert first["status"] == second["status"] == "complete"
    assert len(model_builds) == 1
    assert second["models"]["primary"]["reused"]
    assert not first["models"]["primary"]["reused"]
    for result in (first, second):
        attempt = Path(result["root"])
        evidence = read_json(attempt / "captures/primary/capture.json")
        assert evidence["source"] == str(project_path)
        inputs = {record["path"]: record for record in result["inputs"]}
        for path in frozen_files:
            relative = path.relative_to(authored)
            expected = file_identity(attempt / "inputs" / relative)
            assert inputs[relative.as_posix()] == {
                **expected,
                "path": relative.as_posix(),
            }
            assert evidence["inputs"][str(path)] == expected
            if recipe:
                assert path.read_bytes() == b"live edit"
            else:
                assert not path.exists()


@pytest.mark.parametrize("external", [False, True], ids=["local", "external"])
def test_separate_packaging_selects_image_without_rewriting_build(
    prepared, monkeypatch, tmp_path, external
):
    from pnms_app import images
    from pnms_app.config import load_project

    result = build.build_application(prepared, repository=ROOT)
    assert result["status"] == "complete"
    path = Path(result["root"]) / "build.json"
    if external:
        outside = tmp_path / "external" / path.parent.name
        shutil.copytree(path.parent, outside)
        path = outside / path.name
    original = path.read_bytes()
    identity = file_identity(path)
    image = {"status": "complete", "image_id": "sha256:" + "c" * 64}
    monkeypatch.setattr(
        images,
        "staged_image",
        lambda *a, **kw: nullcontext(images._StagedImage(image, lambda: None)),
    )
    build.package_build(path, project=prepared, repository=ROOT, image="app:1")
    assert path.read_bytes() == original

    moved = prepared["root"].rename(tmp_path / "moved")
    expected = path if external else moved / path.relative_to(prepared["root"])
    project = load_project(
        moved, ROOT, require_sources=False, prefer_frozen=True, image=True
    )
    selected = project["_selected_build"]
    assert selected["_receipt"] == (str(expected.resolve()), identity["sha256"])
    assert selected["image"] == image


@pytest.mark.parametrize(
    "mode",
    [
        "current",
        "explicit",
        "foreign-project",
        "old",
        "tampered",
        "stage",
        "_affine",
        "-affine",
    ],
)
def test_in_project_packaging_keeps_receipt_and_image_publication(
    tmp_path, monkeypatch, capsys, mode
):
    from pnms_app import cli, images
    from pnms_app.common import inventory

    project = {"root": tmp_path}
    root = tmp_path / ".pnms/builds/qualified"
    plugin = root / "plugin"
    adopted = mode in ("_affine", "-affine")
    name = mode if adopted else "app"
    write_json(plugin / "plugin.yaml", {"metadata": {"id": name}})
    authored_base = "runtime@sha256:" + "a" * 64
    captured_base = "runtime@sha256:" + "b" * 64
    document = {
        "schema_version": 1,
        "runtime": "python",
        "name": name,
        "serve": {"image": authored_base},
    }
    if adopted:
        write_json(tmp_path / "plugin.yaml", {"metadata": {"id": name}})
    else:
        write_json(tmp_path / "pnms.yaml", document)
    receipt = root / "build.json"
    record = {
        "schema_version": 1,
        "build_id": root.name,
        "status": "complete",
        "name": name,
        "runtime": "python",
        "python": {"plugin_root": "plugin", "files": inventory(plugin)},
    }
    if mode != "old":
        record["application"] = (
            {
                "schema_version": 1,
                "runtime": "python",
                "name": name,
                "plugin": ".",
            }
            if adopted
            else {**document, "serve": {"image": captured_base}}
        )
    write_json(receipt, record)
    build.publish(project, root)
    pointer = (tmp_path / ".pnms/last-build.json").read_bytes()
    original = receipt.read_bytes()
    requested, promoted = [], []

    def stage(settings, *args, **kwargs):
        requested.append(settings)
        if mode == "stage":
            write_json(receipt, {**record, "changed": True})

        def promote():
            promoted.append(True)

        return nullcontext(
            images._StagedImage({"image_id": "sha256:" + "c" * 64}, promote)
        )

    if mode == "tampered":
        write_json(receipt, {**record, "changed": True})
    if mode == "current":
        (tmp_path / "pnms.yaml").write_text("invalid: [")
    elif mode == "foreign-project":
        write_json(tmp_path / "pnms.yaml", {**document, "name": "other-project"})
    monkeypatch.setattr(images, "staged_image", stage)
    monkeypatch.chdir(tmp_path)
    arguments = (
        ["build", "."]
        if adopted or mode in ("explicit", "foreign-project")
        else ["build"]
    )
    arguments += [
        "--from-build",
        str(receipt),
        "--image",
        "app:1",
        "--repository",
        str(ROOT),
    ]
    status = cli.main(arguments)
    output = capsys.readouterr()
    image_pointer = tmp_path / ".pnms/last-image.json"
    if mode in ("tampered", "stage"):
        assert status == 2 and "successful build receipt changed" in output.err
        assert len(requested) == (mode == "stage")
        assert not promoted and not image_pointer.exists()
    elif mode == "foreign-project":
        assert status == 2 and "this application's completed build.json" in output.err
        assert not requested and not promoted and not image_pointer.exists()
    else:
        assert status == 0, output.err
        assert promoted == [True]
        assert requested[0]["name"] == name
        if adopted:
            assert requested[0]["plugin"] == "."
        else:
            assert requested[0]["serve"]["image"] == (
                authored_base if mode == "old" else captured_base
            )
        assert read_json(image_pointer)["identity"] == file_identity(receipt)
        assert receipt.read_bytes() == original
    assert (tmp_path / ".pnms/last-build.json").read_bytes() == pointer


def test_unpublished_container_stage_does_not_replace_prior_success(prepared):
    previous = build.build_application(prepared, repository=ROOT)
    staged = build.build_application(prepared, repository=ROOT, publish_result=False)
    assert staged["status"] == "complete"
    assert staged["build_id"] != previous["build_id"]
    assert build.last_build(prepared)["build_id"] == previous["build_id"]


def _raw_project(project):
    import struct

    project["ingress"] = {
        "content_type": "multipart/form-data",
        "files": [
            {
                "name": "features",
                "required": True,
                "media_types": ["application/octet-stream"],
                "max_size_mb": 1,
            }
        ],
    }
    project["workflow"]["tensor_adapter"] = {
        "model_alias": "primary",
        "inputs": {"input": {"request_field": "values", "codec": "raw-fp32-le"}},
        "outputs": {"output": {"response_field": "values", "codec": "json-array-fp32"}},
    }
    source = project["root"] / "fixtures/features.f32"
    source.write_bytes(struct.pack("<2f", 1, 2))
    cases = read_json(project["root"] / "fixtures/cases.json")
    cases["cases"][0]["request"] = {
        "values": {
            "artifact": "features",
            "dtype": "float32",
            "shape": [2],
            "byte_order": "little",
            "layout": "contiguous",
            "size_bytes": 8,
        }
    }
    cases["cases"][0]["inputs"] = {"features": "fixtures/features.f32"}
    write_json(project["root"] / "fixtures/cases.json", cases)
    return source


@pytest.mark.parametrize(
    ("alias", "direction", "name", "dtype", "shape"),
    [
        ("primary", "inputs", "input", "int64", [2]),
        ("secondary", "outputs", "output", "float32", [-1]),
    ],
    ids=["raw-input-dtype", "unselected-model-shape"],
)
def test_build_rejects_incompatible_host_tensors_before_running_fixtures(
    prepared, monkeypatch, alias, direction, name, dtype, shape
):
    from pnms_app import model, native

    if alias == "primary":
        _raw_project(prepared)
    else:
        prepared["models"][alias] = dict(prepared["models"]["primary"])
        fixtures = prepared["root"] / "fixtures/self-test.json"
        self_tests = read_json(fixtures)
        self_tests[alias] = self_tests["primary"]
        write_json(fixtures, self_tests)

    build_models = model.build_models

    def compile_models(project, output, **kwargs):
        result = build_models(project, output, **kwargs)
        models = result["models"]
        primary = models["primary"]
        if alias != "primary":
            root = output / alias
            package = root / "model/backends/aoti"
            shutil.copytree(primary["package"], package)
            models[alias] = {
                **primary,
                "output_root": str(root),
                "package": str(package),
            }
        manifest_path = Path(models[alias]["package"]) / "model.json"
        manifest = read_json(manifest_path)
        manifest[direction][0].update(dtype=dtype, shape=shape)
        write_json(manifest_path, manifest)
        return result

    def run_fixture(*args, **kwargs):
        pytest.fail("an incompatible model reached the native runner")

    monkeypatch.setattr(model, "build_models", compile_models)
    monkeypatch.setattr(native, "run_bundle", run_fixture)
    with pytest.raises(
        ValueError, match="native workflow host requires static FP32 tensors"
    ) as error:
        build.build_application(prepared, repository=ROOT)
    assert f"{alias}.{direction}.{name}" in str(error.value)
    assert not (prepared["root"] / ".pnms/last-build.json").exists()


@pytest.mark.parametrize("fixture_style", ["inputs", "files"])
def test_raw_fixture_inputs_are_sealed_passed_and_projected_to_http(
    prepared, monkeypatch, tmp_path, fixture_style
):
    from pnms_app import bundle, native
    from pnms_app.common import legacy_module
    import shutil

    source = _raw_project(prepared)
    expected = source.read_bytes()
    if fixture_style == "files":
        cases = read_json(prepared["root"] / "fixtures/cases.json")
        case = cases["cases"][0]
        case.pop("inputs")
        case["files"] = {
            "features": {
                "source": "fixtures/features.f32",
                "media_type": "application/octet-stream",
            }
        }
        write_json(prepared["root"] / "fixtures/cases.json", cases)
    calls = []

    def run(bundle_path, request, output, **kwargs):
        inputs = kwargs.get("inputs", {})
        assert set(inputs) == {"features"}, "fixture files must reach the native runner"
        path = Path(inputs["features"])
        assert path.is_relative_to(bundle_path)
        assert path.read_bytes() == expected
        calls.append(inputs)
        return {"result": {"payload": {"values": [3, 5]}}}

    monkeypatch.setattr(native, "run_bundle", run)
    result = build.build_application(prepared, repository=ROOT)
    original = Path(result["root"]) / "bundle"
    moved = tmp_path / "moved-bundle"
    shutil.copytree(original, moved)
    shutil.rmtree(prepared["root"])
    bundle.verify(moved, result["bundle_digest"])
    cases = read_json(moved / "fixtures/cases.json")
    assert (moved / cases["cases"][0]["inputs"]["features"]).read_bytes() == expected
    plugin = moved / "configuration/plugin/plugin.yaml"
    manifest = legacy_module(ROOT, "plugin_runtime").load_plugin_manifest(plugin)
    assert manifest["ingress"]["content_types"] == ["multipart/form-data"]
    assert manifest["ingress"]["form_schema"] == "request.schema.json"
    assert manifest["ingress"]["files"] == prepared["ingress"]["files"]
    deployed = bundle.materialize_deployment(
        moved,
        tmp_path / "launch",
        artifact_root=tmp_path / "uploads",
        input_cache=tmp_path / "cache",
    )
    assert deployed["input_files"] == {
        "features": {
            "required": True,
            "media_types": ["application/octet-stream"],
            "max_size_bytes": 1048576,
        }
    }
    assert deployed["ingress_root"] == str(tmp_path / "uploads")
    assert deployed["manifest_version"] == manifest["metadata"]["version"]
    assert len(calls) == 1


@pytest.mark.parametrize("tamper", [False, True])
def test_build_executes_fixture_with_its_explicit_captured_media_type(
    prepared, monkeypatch, tamper
):
    from pnms_app import native

    source = prepared["root"] / "fixtures" / ("upload.txt" if tamper else "upload.data")
    source.write_bytes(b"customer input")
    prepared["ingress"] = {
        "content_type": "multipart/form-data",
        "files": [
            {
                "name": "features",
                "required": True,
                "media_types": ["text/plain"],
                "max_size_mb": 1,
            }
        ],
    }
    cases_path = prepared["root"] / "fixtures/cases.json"
    cases = read_json(cases_path)
    cases["cases"][0]["files"] = {
        "features": {
            "source": source.relative_to(prepared["root"]).as_posix(),
            "media_type": "text/plain",
        }
    }
    write_json(cases_path, cases)
    envelopes = []

    def execute(arguments, **kwargs):
        envelope = read_json(arguments[arguments.index("--request") + 1])
        envelopes.append(envelope)
        write_json(
            arguments[arguments.index("--output") + 1],
            {
                "payload": {
                    "values": [
                        2 * value + 1 for value in envelope["parameters"]["values"]
                    ]
                }
            },
        )

    def run(bundle_path, request, output, **kwargs):
        if tamper:
            Path(kwargs["inputs"]["features"]).write_bytes(b"tampered input")
        return run_native_bundle(bundle_path, request, output, **kwargs)

    monkeypatch.setattr(native, "run_bundle", run)
    monkeypatch.setattr(native, "_execute", execute)
    if tamper:
        with pytest.raises(ValueError, match="captured identity"):
            build.build_application(prepared, repository=ROOT)
        assert not envelopes
        assert not (prepared["root"] / ".pnms/last-build.json").exists()
        return
    result = build.build_application(prepared, repository=ROOT)

    assert result["checks"]["application"] == "passed"
    assert len(envelopes) == 1
    assert envelopes[0]["input_metadata"]["features"]["media_type"] == "text/plain"
    location = Path(result["root"]) / result["bundle"]
    sealed = read_json(location / "fixtures/cases.json")["cases"][0]["files"][
        "features"
    ]
    assert sealed["media_type"] == "text/plain"
    assert envelopes[0]["input_metadata"]["features"]["sha256"] == sealed["sha256"]
    assert (
        envelopes[0]["input_metadata"]["features"]["size_bytes"] == sealed["size_bytes"]
    )


@pytest.mark.parametrize(
    "violation",
    [
        "missing-ingress",
        "missing-file",
        "undeclared-file",
        "escape",
        "media-type",
        "oversized",
    ],
)
def test_raw_fixture_contract_errors_fail_before_native_execution(
    prepared, monkeypatch, violation
):
    from pnms_app import native

    _raw_project(prepared)
    cases = read_json(prepared["root"] / "fixtures/cases.json")
    case = cases["cases"][0]
    if violation == "missing-ingress":
        prepared.pop("ingress")
    elif violation == "missing-file":
        case.pop("inputs")
    elif violation == "undeclared-file":
        case["inputs"]["untrusted"] = "fixtures/features.f32"
    elif violation == "media-type":
        case.pop("inputs")
        case["files"] = {
            "features": {"source": "fixtures/features.f32", "media_type": "image/png"}
        }
    elif violation == "oversized":
        (prepared["root"] / "fixtures/features.f32").write_bytes(
            b"x" * (1024 * 1024 + 1)
        )
    else:
        case["inputs"]["features"] = "../outside.f32"
        (prepared["root"].parent / "outside.f32").write_bytes(b"outside")
    write_json(prepared["root"] / "fixtures/cases.json", cases)
    calls = []

    def execute(*args, **kwargs):
        calls.append(args)
        return {"result": {"payload": {"values": [3, 5]}}}

    monkeypatch.setattr(native, "run_bundle", execute)
    with pytest.raises(ValueError, match="ingress|fixture|contained|file|input"):
        build.build_application(prepared, repository=ROOT)
    assert not calls


def test_native_build_preserves_explicit_empty_schemas(prepared):
    prepared["workflow"]["template"] = "custom"
    prepared["schemas"] = {"request": {}, "result": {}}

    result = build.build_application(prepared, repository=ROOT)
    configuration = Path(result["root"]) / result["bundle"] / "configuration"

    for directory in (configuration, configuration / "plugin"):
        assert read_json(directory / "request.schema.json") == {}
        assert read_json(directory / "result.schema.json") == {}


def test_native_build_preserves_file_based_boolean_schemas(prepared):
    schema_path = "schemas/allow.json"
    write_json(prepared["root"] / schema_path, True)
    prepared["schemas"] = {"request": schema_path, "result": schema_path}

    built = build.build_application(prepared, repository=ROOT)
    configuration = Path(built["root"]) / built["bundle"] / "configuration"
    assert read_json(configuration / "request.schema.json") is True
    assert read_json(configuration / "result.schema.json") is True


@pytest.mark.parametrize("kind", ["request", "result"])
@pytest.mark.parametrize("reference", ["relative", "absolute-self", "fragment"])
def test_native_build_admits_only_local_schema_references(
    prepared, monkeypatch, kind, reference
):
    from pnms_app import bundle, native

    schema_id = "https://example.invalid/native.schema.json"
    fragment = "#/$defs/feature"
    ref = {
        "relative": "other.schema.json",
        "absolute-self": schema_id + fragment,
        "fragment": fragment,
    }[reference]
    field = "optional" if reference == "relative" else "values"
    schema = {
        "$id": schema_id,
        "$defs": {"feature": {"type": "array", "items": {"type": "number"}}},
        "type": "object",
        "properties": {field: {"allOf": [{"$ref": ref}]}},
    }
    if kind == "request":
        prepared["schemas"] = {kind: schema}
    else:
        schema_path = "schemas/result.json"
        write_json(prepared["root"] / schema_path, schema)
        prepared["schemas"] = {kind: schema_path}

    def execute(arguments, **_kwargs):
        write_json(
            arguments[arguments.index("--output") + 1],
            {"payload": {"values": [3, 5]}, "artifacts": []},
        )

    monkeypatch.setattr(native, "run_bundle", run_native_bundle)
    monkeypatch.setattr(native, "_execute", execute)

    if reference != "fragment":
        with pytest.raises(
            ValueError,
            match=f"{kind}_schema: schema references must be local fragments",
        ):
            build.build_application(prepared, repository=ROOT)
        assert not (prepared["root"] / ".pnms/last-build.json").exists()
        return

    built = build.build_application(prepared, repository=ROOT)
    deployment = bundle.materialize_deployment(
        Path(built["root"]) / built["bundle"],
        prepared["root"] / "deployment",
        artifact_root=prepared["root"] / "artifacts",
        input_cache=prepared["root"] / "input-cache",
    )
    assert (
        deployment["request_schema" if kind == "request" else "response_schema"]
        == schema
    )


@pytest.mark.parametrize("name_length", [121, 122])
def test_generated_native_executor_class_obeys_worker_length_limit(
    prepared, capsys, name_length
):
    from pnms_app import bundle, cli
    from pnms_app.config import load_project

    name = "a" * name_length
    root = prepared["root"]
    (root / "pnms.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "name": name,
                "runtime": "cpp",
                "build": {"environment": "local"},
                "models": {"primary": {"project": "model/model-build.json"}},
            }
        ),
        encoding="utf-8",
    )
    repository = ["--repository", str(ROOT)]
    commands = (["check", str(root), "--config-only"], ["build", str(root), "--plan"])
    if name_length == 122:
        with pytest.raises(ValueError, match="native executor class.*128 bytes"):
            load_project(root, ROOT)
        for command in commands:
            assert cli.main([*command, *repository]) == 2
            assert "native executor class" in capsys.readouterr().err
        assert not (root / ".pnms").exists()
        return

    assert cli.main([*commands[1], *repository]) == 0, capsys.readouterr().err
    project = load_project(root, ROOT)
    built = build.build_application(project, repository=ROOT)
    location = Path(built["root"]) / built["bundle"]
    assert (location / "configuration/plugin/plugin.yaml").is_file()
    deployment = bundle.materialize_deployment(
        location,
        project["root"] / "deployment",
        artifact_root=project["root"] / "artifacts",
        input_cache=project["root"] / "input-cache",
    )
    assert deployment["workflow_id"] == name
    assert deployment["executor_class"] == f"native.{name}"
    assert len(deployment["executor_class"].encode("utf-8")) == 128


@pytest.mark.parametrize("name_length", [122, 129])
def test_native_init_rejects_overlength_generated_executor_class(
    tmp_path, capsys, name_length
):
    from pnms_app import cli

    model = tmp_path / "model-build.json"
    model.write_text("{}")
    name = "a" * name_length
    root = tmp_path / name
    status = cli.main(
        [
            "init",
            str(root),
            "--runtime",
            "cpp",
            "--model-project",
            str(model),
            "--repository",
            str(ROOT),
        ]
    )
    assert status == 2
    assert "native executor class" in capsys.readouterr().err
    assert not root.exists()


def test_generated_native_executor_class_is_checked_before_build_work(prepared):
    prepared["name"] = "a" * 122

    with pytest.raises(ValueError, match="native executor class.*128 bytes"):
        build.build_application(prepared, repository=ROOT)

    assert not (prepared["root"] / ".pnms").exists()


def test_adopted_native_executor_class_is_independent_of_application_name(
    prepared, monkeypatch
):
    from pnms_app import native
    from pnms_app.common import legacy_module
    from pnms_app.config import load_project

    root = prepared["root"]
    name = "a" * 122
    executor = "native.authored"
    legacy_module(ROOT, "native_workflow").init_native(root, force=True)
    manifest_path = root / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["metadata"]["id"] = name
    manifest["runtime"]["executor_class"] = executor
    manifest["pipeline"]["stages"][1]["queue"] = f"execute.{executor}"
    write_json(manifest_path, manifest)
    release_path = root / "release.yaml"
    release = yaml.safe_load(release_path.read_text())
    release["workflow"] = name
    write_json(release_path, release)

    def run_bundle(_bundle, request, _output, **_kwargs):
        values = read_json(request)["values"]
        return {"result": {"payload": {"values": [2 * value + 1 for value in values]}}}

    monkeypatch.setattr(native, "run_bundle", run_bundle)
    project = load_project(root, ROOT)
    built = build.build_application(project, repository=ROOT)

    descriptor = read_json(Path(built["root"]) / built["bundle"] / "bundle.json")
    assert descriptor["name"] == name
    assert descriptor["executor_class"] == executor


def test_pnms_native_ingress_uses_existing_form_schema_contract(prepared):
    from pnms_app.config import load_project
    import yaml

    _raw_project(prepared)
    custom_schema = {
        "type": "object",
        "required": ["values"],
        "properties": {"values": {"type": "object"}},
        "additionalProperties": False,
    }
    write_json(prepared["root"] / "schemas/raw-request.json", custom_schema)
    prepared["ingress"]["form_schema"] = "schemas/raw-request.json"
    document = {
        "schema_version": 1,
        "name": "app",
        "runtime": "cpp",
        "models": {"primary": {"project": "model/model-build.json"}},
        "ingress": prepared["ingress"],
        "workflow": prepared["workflow"],
    }
    (prepared["root"] / "pnms.yaml").write_text(yaml.safe_dump(document))
    parsed = load_project(prepared["root"], ROOT)
    assert parsed["ingress"] == prepared["ingress"]
    result = build.build_application(parsed, repository=ROOT)
    root = Path(result["root"]) / "bundle"
    assert read_json(root / "configuration/request.schema.json") == custom_schema
    assert read_json(root / "configuration/plugin/request.schema.json") == custom_schema


def test_native_ingress_rejects_different_json_and_form_schemas(prepared):
    _raw_project(prepared)
    prepared["ingress"]["files"][0]["required"] = False
    prepared["ingress"].update(
        content_types=["application/json", "multipart/form-data"],
        json_schema_inline={"type": "object", "required": ["one"]},
        form_schema_inline={"type": "object", "required": ["two"]},
    )
    with pytest.raises(ValueError, match="same request schema"):
        build.build_application(prepared, repository=ROOT)


@pytest.mark.parametrize(
    ("content_type", "schema_key"),
    [
        ("application/json", "json_schema_inline"),
        ("multipart/form-data", "form_schema_inline"),
    ],
)
@pytest.mark.parametrize(
    ("request_schema", "transport_schema"),
    [
        pytest.param({}, {"type": "object"}, id="empty-schema"),
        pytest.param({"const": True}, {"const": 1}, id="boolean-vs-integer"),
    ],
)
def test_native_ingress_rejects_conflict_with_explicit_request_schema(
    prepared, content_type, schema_key, request_schema, transport_schema
):
    prepared["schemas"] = {"request": request_schema}
    prepared["ingress"] = {
        "content_type": content_type,
        schema_key: transport_schema,
    }

    with pytest.raises(ValueError, match="same request schema"):
        build.build_application(prepared, repository=ROOT)


def test_native_ingress_accepts_shared_schema_file_with_authored_numbers(prepared):
    import json

    schema_path = "request.json"
    (prepared["root"] / schema_path).write_text(
        '{"type": "object", "examples": [-0, 18446744073709551617]}'
    )
    prepared["schemas"] = {"request": schema_path}
    prepared["ingress"] = {
        "content_type": "application/json",
        "json_schema": schema_path,
    }

    built = build.build_application(prepared, repository=ROOT)
    configuration = Path(built["root"]) / built["bundle"] / "configuration"
    schema = json.loads((configuration / "request.schema.json").read_text())
    assert schema["examples"] == [0, 18446744073709551617]


@pytest.mark.parametrize(
    "runner_path", ["bin/pnms-native-run.exe", "libexec/custom-run"]
)
def test_bundle_records_actual_installed_runner_path(
    prepared, monkeypatch, runner_path
):
    from pnms_app import native

    original = native.build_workflow

    def workflow(*args, **kwargs):
        installed = original(*args, **kwargs)
        runner = Path(installed["install_root"]) / runner_path
        runner.parent.mkdir(parents=True, exist_ok=True)
        Path(installed["runner"]).rename(runner)
        return {**installed, "runner": str(runner)}

    monkeypatch.setattr(native, "build_workflow", workflow)
    result = build.build_application(prepared, repository=ROOT)
    location = Path(result["root"]) / "bundle"
    relative = f"workflow/{runner_path}"
    assert read_json(location / "bundle.json")["workflow"]["runner"] == relative
    assert (location / relative).read_text() == "native runner"


def test_bundle_rejects_runner_metadata_outside_install(prepared, monkeypatch):
    from pnms_app import native

    original = native.build_workflow
    external = prepared["root"] / "external-runner"
    external.write_text("external executable")

    def workflow(*args, **kwargs):
        return {**original(*args, **kwargs), "runner": str(external)}

    monkeypatch.setattr(native, "build_workflow", workflow)
    with pytest.raises(ValueError, match="is not in the subpath"):
        build.build_application(prepared, repository=ROOT)


def test_frozen_native_run_and_serve_allow_removed_workflow_dependency(
    prepared, monkeypatch
):
    from pnms_app import admission, cli, service
    from pnms_app.config import load_project

    root = prepared["root"]
    dependency = root / "build-input.txt"
    dependency.write_text("needed during compilation")
    write_json(
        root / "pnms.yaml",
        {
            "schema_version": 1,
            "runtime": "cpp",
            "name": "app",
            "models": {"primary": {"project": "model/model-build.json"}},
            "workflow": {"dependencies": [dependency.name]},
        },
    )
    completed = build.build_application(load_project(root, ROOT), repository=ROOT)
    dependency.unlink()

    monkeypatch.setattr(admission, "local_environment", lambda *args: {})
    monkeypatch.setattr(admission, "verify_providers", lambda *args, **kwargs: None)

    def serve(project, selected, **kwargs):
        assert selected["build_id"] == completed["build_id"]
        return {"status": "served"}

    monkeypatch.setattr(service, "serve", serve)
    request = root / "request.json"
    write_json(request, {"values": [1, 2]})
    run_args = cli.parser().parse_args(["run", str(root), "--input", str(request)])
    assert cli.execute(run_args)["result"]["payload"] == {"values": [3, 5]}
    serve_args = cli.parser().parse_args(["serve", str(root)])
    assert cli.execute(serve_args) == {"status": "served"}


@pytest.mark.parametrize("allocation", [None, "0,1", "1,0"])
@pytest.mark.parametrize("launch", ["run", "dev-serve", "image-serve"])
def test_native_launch_uses_effective_build_gpu(
    prepared, monkeypatch, allocation, launch
):
    import subprocess

    from pnms_app import admission, cli, gpu, model, service

    root = prepared["root"]
    write_json(
        root / "pnms.yaml",
        {
            "schema_version": 1,
            "runtime": "cpp",
            "name": "app",
            "models": {"primary": {"project": "model/model-build.json"}},
            "build": {"gpu": "0"},
        },
    )
    request = root / "request.json"
    write_json(request, {"values": [1, 2]})
    compatible = "GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    incompatible = "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    devices = [incompatible, compatible]
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    if allocation is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", allocation)
    build_models = model.build_models

    def compile_models(project, output, **options):
        assert options["gpu"] == "1"
        result = build_models(project, output, **options)
        result["environment"]["gpu"].update(
            uuid=compatible,
            binding=allocation.split(",")[1] if allocation else compatible,
            logical_index=1,
        )
        return result

    monkeypatch.setattr(model, "build_models", compile_models)
    build_args = cli.parser().parse_args(["build", str(root), "--gpu", "1"])
    built = cli.execute(build_args)
    assert built["application"]["build"]["gpu"] == "0"
    assert built["gpu_selector"] == "1"
    receipt = Path(built["root"]) / "build.json"
    image = {
        "image_id": "sha256:" + "a" * 64,
        "image_config_digest": "sha256:" + "b" * 64,
    }
    if launch == "image-serve":
        build.publish_image(prepared, receipt, image)

    def resolve_uuid(ordinal, environment):
        assert environment.get("CUDA_VISIBLE_DEVICES") == allocation
        assert environment.get("CUDA_DEVICE_ORDER") == "FASTEST_FIRST"
        return devices[ordinal] if isinstance(ordinal, int) else ordinal

    run_subprocess = subprocess.run

    def probe(command, **options):
        if command[0] == "nvidia-smi":
            device = command[1].removeprefix("--id=")
            target = {
                incompatible: "NVIDIA A100-SXM4-80GB, 8.0",
                compatible: "NVIDIA H100 80GB HBM3, 9.0",
            }[device]
            return subprocess.CompletedProcess(
                command, 0, f"{target}, 570.1, Disabled, {device}\n", ""
            )
        return run_subprocess(command, **options)

    monkeypatch.setattr(gpu, "_physical_cuda_uuid", resolve_uuid)
    monkeypatch.setattr(subprocess, "run", probe)
    monkeypatch.setattr(admission, "verify_providers", lambda *args, **kwargs: None)
    monkeypatch.setattr(service, "_available", lambda *args, **kwargs: None)
    serve = service.serve

    def plan(*args, **kwargs):
        return serve(*args, dry_run=True, **kwargs)

    monkeypatch.setattr(service, "serve", plan)
    arguments = {
        "run": ["run", str(root), "--input", str(request)],
        "dev-serve": ["serve", str(root), "--dev"],
        "image-serve": ["serve", str(root)],
    }[launch]

    def execute(*options):
        return cli.execute(cli.parser().parse_args([*arguments, *options]))

    def verify_launch(expected, *options):
        if launch == "run":
            if expected == incompatible:
                with pytest.raises(ValueError, match="GPU target differs"):
                    execute(*options)
            else:
                assert execute(*options)["result"]["payload"] == {"values": [3, 5]}
        elif launch == "dev-serve":
            assert execute(*options)["environment"]["CUDA_VISIBLE_DEVICES"] == expected
        else:
            argv = execute(*options)["argv"]
            device = (
                "0" if allocation is None and expected == incompatible else expected
            )
            assert argv[argv.index("--gpus") + 1] == f"device={device}"
            assert "CUDA_VISIBLE_DEVICES=0" in argv

    verify_launch(compatible)
    verify_launch(incompatible, "--gpu", "0")
    legacy = read_json(receipt)
    legacy.pop("gpu_selector")
    write_json(receipt, legacy)
    build.publish(prepared, receipt.parent)
    if launch == "image-serve":
        build.publish_image(prepared, receipt, image)
    verify_launch(incompatible)
    if launch != "image-serve" or allocation:
        verify_launch(compatible, "--gpu", "1")
