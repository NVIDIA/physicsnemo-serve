"""Existing native plugins use the common local application path unchanged."""

import hashlib
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "application-cli/src"))
from pnms_app.common import legacy_module  # noqa: E402
from pnms_app.config import load_project  # noqa: E402
from test_pnms_build import prepared  # noqa: E402,F401


def files(root):
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize(
    "backend,template,content_type",
    [
        ("aoti", "tensor", "application/json"),
        ("tensorrt", "cpp", "application/json"),
        ("tensorrt", "tensor", "multipart/form-data"),
    ],
)
def test_legacy_native_project_is_adopted_without_migration(
    tmp_path, backend, template, content_type
):
    root = tmp_path / "existing-native"
    legacy_module(ROOT, "native_workflow").init_native(
        root, backend=backend, template=template, content_type=content_type
    )
    original = files(root)

    project = load_project(root, ROOT)

    assert project["runtime"] == "cpp"
    assert project["name"] == "existing-native"
    assert project["backend"] == backend
    assert project["build"]["environment"] == "local"
    assert project["models"]["primary"]["project"] == root / "model/model-build.json"
    assert project["workflow"]["template"] == (
        "tensor" if template == "tensor" else "custom"
    )
    assert project["ingress"]["default_content_type"] == content_type
    assert project["fixtures"] == {
        "cases": "fixtures/cases.json",
        "self_test": "fixtures/self-test.json",
        "required_cases": ["default", "alternate"],
    }
    if template == "cpp":
        assert project["workflow"]["source_dir"] == "native"
        assert project["workflow"]["target"] == "my_native_workflow"
    assert files(root) == original
    assert not (root / "pnms.yaml").exists()
    assert "lepton" not in project["document"]


def test_legacy_adoption_rejects_conflicting_request_schemas(tmp_path):
    import yaml

    root = tmp_path / "existing-native"
    legacy_module(ROOT, "native_workflow").init_native(root)
    path = root / "plugin.yaml"
    manifest = yaml.safe_load(path.read_text())
    manifest["ingress"].update(
        content_types=["application/json", "multipart/form-data"],
        form_schema="schemas/form.json",
    )
    path.write_text(yaml.safe_dump(manifest))
    (root / "schemas/request.json").write_text('{"const": true}')
    (root / "schemas/form.json").write_text('{"const": 1}')

    with pytest.raises(ValueError, match="one canonical parameter schema"):
        load_project(root, ROOT)


@pytest.mark.parametrize(
    "alias", ["absolute", "../victim.dat", r"..\victim.dat", r"C:\victim.dat"]
)
def test_legacy_unsafe_asset_alias_is_rejected_before_adoption(tmp_path, alias):
    import yaml

    root = tmp_path / "existing-native"
    legacy_module(ROOT, "native_workflow").init_native(root)
    victim = tmp_path / "victim.dat"
    victim.write_bytes(b"original outside bytes")
    (root / "asset.dat").write_bytes(b"replacement asset bytes")
    path = root / "release.yaml"
    release = yaml.safe_load(path.read_text())
    release["assets"] = [
        {
            "name": str(victim) if alias == "absolute" else alias,
            "source": "asset.dat",
            "destination": "assets/asset.dat",
        }
    ]
    path.write_text(yaml.safe_dump(release, sort_keys=False))
    original = files(root)

    with pytest.raises(ValueError, match="asset alias"):
        load_project(root, ROOT)

    assert victim.read_bytes() == b"original outside bytes"
    assert files(root) == original
    assert not (root / ".pnms").exists()


def test_legacy_assets_preserve_authored_destinations(prepared, monkeypatch, tmp_path):  # noqa: F811
    import yaml

    from pnms_app import build, bundle, native
    from pnms_app.common import read_json

    root = prepared["root"]
    helper = legacy_module(ROOT, "native_workflow")
    helper.init_native(root, template="cpp", force=True)
    (root / "coefficients.json").write_text('{"coefficient": 2}')
    (root / "bias.dat").write_bytes(b"1")
    path = root / "release.yaml"
    release = yaml.safe_load(path.read_text())
    release["assets"] = [
        {
            "source": "coefficients.json",
            "destination": "assets/calibration/coefficients.json",
        },
        {
            "name": "bias.lookup",
            "source": "bias.dat",
            "destination": "assets/calibration/bias.dat",
        },
    ]
    path.write_text(yaml.safe_dump(release))

    def run_bundle(_bundle, request, _output, **_kwargs):
        return {
            "result": {
                "payload": {
                    "values": [2 * value + 1 for value in read_json(request)["values"]]
                }
            }
        }

    monkeypatch.setattr(native, "run_bundle", run_bundle)
    built = build.build_application(load_project(root, ROOT), repository=ROOT)
    location = Path(built["root"]) / built["bundle"]
    expected = {
        item["name"]: item["destination"]
        for item in helper.resolve_release(root)["assets"]
    }
    assert read_json(location / "configuration/workflow.json")["assets"] == expected

    deployment = bundle.materialize_deployment(
        location,
        tmp_path / "deployment",
        artifact_root=tmp_path / "artifacts",
        input_cache=tmp_path / "inputs",
    )
    assets = {
        alias: Path(path) for alias, path in deployment["workflow"]["assets"].items()
    }
    assert assets == {alias: location / path for alias, path in expected.items()}
    assert assets["coefficients"].read_text() == '{"coefficient": 2}'
    assert assets["coefficients"].with_name("bias.dat").read_bytes() == b"1"


@pytest.mark.parametrize("executor_class", ["native.original", "default"])
def test_legacy_build_preserves_the_authored_public_contract(
    prepared,  # noqa: F811
    monkeypatch,
    executor_class,
):
    import yaml
    from pnms_app import build, native
    from pnms_app.common import read_json

    root = prepared["root"]
    helper = legacy_module(ROOT, "native_workflow")
    helper.init_native(root, force=True)
    manifest_path = root / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["metadata"]["version"] = "2.3.0"
    manifest["metadata"]["display_name"] = "Original customer workflow"
    if executor_class == "default":
        manifest["runtime"].pop("executor_class")
    else:
        manifest["runtime"]["executor_class"] = executor_class
    manifest["pipeline"]["stages"][1]["queue"] = f"execute.{executor_class}"
    manifest["resources"]["defaults"]["memory_mb"] = 4096
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    original = files(root)
    managed = helper.resolve_release(root)
    assert managed["runtime"]["executor_class"] == executor_class
    project = load_project(root, ROOT)

    def run_bundle(_bundle, request, _output, **kwargs):
        values = read_json(request)["values"]
        return {"result": {"payload": {"values": [2 * value + 1 for value in values]}}}

    monkeypatch.setattr(native, "run_bundle", run_bundle)
    built = build.build_application(project, repository=ROOT)

    location = Path(built["root"]) / built["bundle"]
    projection = location / "configuration/plugin/plugin.yaml"
    materialized = read_json(projection)
    assert materialized["metadata"] == manifest["metadata"]
    assert materialized["runtime"] == manifest["runtime"]
    assert (
        legacy_module(ROOT, "plugin_runtime").load_plugin_manifest(projection)[
            "runtime"
        ]["executor_class"]
        == executor_class
    )
    assert read_json(location / "bundle.json")["executor_class"] == executor_class
    assert materialized["pipeline"]["stages"] == manifest["pipeline"]["stages"]
    assert materialized["resources"] == manifest["resources"]
    assert all(files(root)[name] == digest for name, digest in original.items())
    assert not (root / "pnms.yaml").exists()


@pytest.mark.parametrize(
    ("field", "max_size_mb"),
    [("_features", 1), ("-features", 1), ("features", 2**44 - 1)],
    ids=["leading-underscore", "leading-hyphen", "max-size"],
)
def test_legacy_build_preserves_multipart_file_policy(
    prepared,  # noqa: F811
    monkeypatch,
    tmp_path,
    field,
    max_size_mb,
):
    import shutil
    import struct
    import yaml

    from pnms_app import build, bundle, native
    from pnms_app.common import file_identity, read_json, write_json

    root = prepared["root"]
    helper = legacy_module(ROOT, "native_workflow")
    helper.init_native(root, content_type="multipart/form-data", force=True)
    manifest_path = root / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    ingress = manifest["ingress"]
    ingress.pop("content_type")
    ingress["files"][0].update(name=field, max_size_mb=max_size_mb)
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    schema_path = root / "schemas/request.json"
    schema = read_json(schema_path)
    schema["properties"]["values"]["properties"]["artifact"]["const"] = field
    write_json(schema_path, schema)
    cases_path = root / "fixtures/cases.json"
    cases = read_json(cases_path)
    for case in cases["cases"]:
        case["request"]["values"]["artifact"] = field
        case["files"][field] = case["files"].pop("features")
    write_json(cases_path, cases)
    example_path = root / "examples/default_request.multipart.json"
    example = read_json(example_path)
    example["form_fields"]["values"]["artifact"] = field
    example["files"][field] = example["files"].pop("features")
    write_json(example_path, example)
    managed = helper.resolve_release(root)

    def run_bundle(bundle, request, _output, *, inputs, **_kwargs):
        assert set(inputs) == {field}
        assert read_json(request)["values"]["artifact"] == field
        source = inputs[field]
        assert source.is_relative_to(bundle) and source.parent.name == field
        values = struct.unpack("<4f", source.read_bytes())
        return {"result": {"payload": {"values": [2 * value + 1 for value in values]}}}

    monkeypatch.setattr(native, "run_bundle", run_bundle)
    built = build.build_application(load_project(root, ROOT), repository=ROOT)

    location = Path(built["root"]) / built["bundle"]
    assert built["checks"]["application"] == "passed"
    assert read_json(location / "bundle.json")["input_files"] == managed["input_files"]
    projected = read_json(location / "configuration/plugin/plugin.yaml")["ingress"]
    assert projected["content_types"] == ["multipart/form-data"]
    assert projected["files"] == ingress["files"]

    relocated = tmp_path / "relocated"
    shutil.copytree(location, relocated, symlinks=True)
    shutil.rmtree(root / "fixtures")
    deployment = bundle.materialize_deployment(
        relocated,
        tmp_path / "deployment",
        artifact_root=tmp_path / "artifacts",
        input_cache=tmp_path / "inputs",
    )
    (startup_case,) = deployment["startup_cases"]
    authored = managed["startup_cases"][0]
    assert {
        key: value for key, value in startup_case.items() if key != "input_artifacts"
    } == {key: value for key, value in authored.items() if key != "input_artifacts"}
    sealed = startup_case["input_artifacts"][field]
    path = Path(sealed["path"])
    assert path.is_relative_to(relocated / "fixtures/inputs")
    assert sealed == {
        **file_identity(path),
        "media_type": "application/octet-stream",
        "path": str(path),
    }


@pytest.mark.parametrize(
    ("required_cases", "valid"),
    [
        (["alternate", "default"], True),
        (["default", "missing"], False),
        (["default"], False),
        (["default", "default"], False),
    ],
)
def test_legacy_build_honors_required_fixture_cases(
    prepared,  # noqa: F811
    monkeypatch,
    required_cases,
    valid,
):
    import yaml

    from pnms_app import build, native
    from pnms_app.common import read_json

    root = prepared["root"]
    helper = legacy_module(ROOT, "native_workflow")
    helper.init_native(root, force=True)
    path = root / "release.yaml"
    release = yaml.safe_load(path.read_text())
    release["qualification"]["required_cases"] = required_cases
    path.write_text(yaml.safe_dump(release))
    requests = []

    def run_bundle(_bundle, request, _output, **kwargs):
        values = read_json(request)["values"]
        requests.append(values)
        return {"result": {"payload": {"values": [2 * value + 1 for value in values]}}}

    monkeypatch.setattr(native, "run_bundle", run_bundle)
    if valid:
        helper.resolve_release(root)
        built = build.build_application(load_project(root, ROOT), repository=ROOT)
        assert built["checks"]["application"] == "passed"
        assert len(requests) == 2
    else:
        for validate in (
            lambda: helper.resolve_release(root),
            lambda: build.build_application(load_project(root, ROOT), repository=ROOT),
        ):
            with pytest.raises(ValueError, match=r"qualification\.required_cases"):
                validate()
        assert not requests
        assert not (root / ".pnms/last-build.json").exists()


@pytest.mark.parametrize(
    ("field", "invalid", "error"),
    [
        ("rtol", True, r"case alternate\.rtol: finite nonnegative tolerance required"),
        ("rtol", 10**309, r"\Anonfinite JSON value: 10{309}\Z"),
        ("atol", -1, r"case alternate\.atol: finite nonnegative tolerance required"),
    ],
    ids=["boolean", "overflow", "negative"],
)
def test_legacy_build_rejects_invalid_fixture_tolerance(
    prepared,  # noqa: F811
    monkeypatch,
    field,
    invalid,
    error,
):
    from pnms_app import build, native
    from pnms_app.common import read_json, write_json

    root = prepared["root"]
    legacy_module(ROOT, "native_workflow").init_native(root, force=True)
    path = root / "fixtures/cases.json"
    cases = read_json(path)
    cases["cases"][1][field] = invalid
    write_json(path, cases)
    executed = []

    def run_bundle(_bundle, request, _output, **_kwargs):
        executed.append(request)
        values = read_json(request)["values"]
        scale = 1 if len(executed) == 1 else 1000
        return {
            "result": {
                "payload": {"values": [scale * (2 * value + 1) for value in values]}
            }
        }

    monkeypatch.setattr(native, "run_bundle", run_bundle)
    with pytest.raises(ValueError, match=error):
        build.build_application(load_project(root, ROOT), repository=ROOT)
    assert not executed


@pytest.mark.parametrize(
    ("startup", "expected", "error"),
    [
        (None, None, None),
        ({"workflow_cases": []}, None, None),
        (
            {"workflow_cases": ["missing"]},
            None,
            "unique existing qualification case names",
        ),
        (
            {"workflow_cases": ["default", "default"]},
            None,
            "16 unique qualification case names",
        ),
        (
            {"workflow_cases": ["default"]},
            {"nested": {}},
            "expected payload/artifact assertion",
        ),
    ],
    ids=["omitted", "empty", "unknown", "duplicate", "empty-golden"],
)
def test_legacy_startup_policy(prepared, monkeypatch, startup, expected, error):  # noqa: F811
    import yaml

    from pnms_app import build, native
    from pnms_app.common import read_json, write_json

    root = prepared["root"]
    legacy_module(ROOT, "native_workflow").init_native(root, force=True)
    profile = root / "release.yaml"
    release = yaml.safe_load(profile.read_text())
    if startup is None:
        release.pop("startup")
    else:
        release["startup"] = startup
    profile.write_text(yaml.safe_dump(release))
    if expected is not None:
        path = root / "fixtures/cases.json"
        cases = read_json(path)
        cases["cases"][0]["expected"] = expected
        write_json(path, cases)
    executed = []

    def run_bundle(_bundle, request, _output, **_kwargs):
        executed.append(request)
        return {
            "result": {
                "payload": {
                    "values": [2 * value + 1 for value in read_json(request)["values"]]
                }
            }
        }

    monkeypatch.setattr(native, "run_bundle", run_bundle)
    if error:
        with pytest.raises(ValueError, match=error):
            build.build_application(load_project(root, ROOT), repository=ROOT)
        assert not executed
        return

    built = build.build_application(load_project(root, ROOT), repository=ROOT)
    location = Path(built["root"]) / built["bundle"]
    assert not read_json(location / "bundle.json").get("startup_cases")
    assert len(executed) == 2


def test_legacy_cli_build_preserves_native_manifest_merge_precedence(
    prepared,  # noqa: F811
    monkeypatch,
):
    from pnms_app import cli, native
    from pnms_app.common import read_json

    root = prepared["root"]
    legacy_module(ROOT, "native_workflow").init_native(root, force=True)
    manifest_path = root / "plugin.yaml"
    source = manifest_path.read_text()
    manifest_path.write_text(
        """\
preferred: &preferred
  id: inherited-id
  display_name: Preferred label
fallback: &fallback
  display_name: Fallback label
  description: Inherited description
metadata:
  <<: [*preferred, *fallback]
  id: app
  version: 2.3.0
"""
        + source[source.index("ingress:") :]
    )

    def run_bundle(_bundle, request, _output, **kwargs):
        values = read_json(request)["values"]
        return {"result": {"payload": {"values": [2 * value + 1 for value in values]}}}

    monkeypatch.setattr(native, "run_bundle", run_bundle)
    args = cli.parser().parse_args(["build", str(root), "--repository", str(ROOT)])

    built = cli.execute(args)

    assert built["status"] == "complete"
    bundle = Path(built["root"]) / built["bundle"]
    manifest = read_json(bundle / "configuration/plugin/plugin.yaml")
    assert manifest["metadata"] == {
        "id": "app",
        "version": "2.3.0",
        "display_name": "Preferred label",
        "description": "Inherited description",
    }


@pytest.mark.parametrize(
    ("operation", "error"),
    [
        ("refine", None),
        ("undeclared", "unknown operation 'undeclared'"),
        (None, "qualification cases must cover every supported operation: refine"),
    ],
)
def test_legacy_build_dispatches_each_fixture_operation(
    prepared,  # noqa: F811
    monkeypatch,
    operation,
    error,
):
    import yaml

    from pnms_app import admission, build, cli, native
    from pnms_app.common import read_json, write_json
    from test_pnms_build import run_native_bundle

    root = prepared["root"]
    helper = legacy_module(ROOT, "native_workflow")
    helper.init_native(root, template="cpp", force=True)
    manifest_path = root / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["ingress"]["operations"] = {
        "default": "predict",
        "allowed": ["predict", "refine"],
    }
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    cases_path = root / "fixtures/cases.json"
    cases = read_json(cases_path)
    if operation is not None:
        cases["cases"][1]["operation"] = operation
    if error is None:
        cases["cases"][1].update(
            rtol=0.001,
            atol=0,
            expected_artifacts={
                "report.bin": {
                    "sha256": hashlib.sha256(b"golden bytes").hexdigest(),
                    "size_bytes": len(b"golden bytes"),
                }
            },
        )
        profile = root / "release.yaml"
        release = yaml.safe_load(profile.read_text())
        release["startup"]["workflow_cases"] = ["alternate", "default"]
        profile.write_text(yaml.safe_dump(release))
    write_json(cases_path, cases)
    envelopes = []

    def execute(arguments, **_kwargs):
        envelope = read_json(arguments[arguments.index("--request") + 1])
        envelopes.append(envelope)
        values = envelope["parameters"]["values"]
        response = {"payload": {"values": [2 * value + 1 for value in values]}}
        if envelope["operation"] == "refine":
            target = Path(envelope["output_dir"]) / "report.bin"
            target.parent.mkdir()
            target.write_bytes(b"golden bytes")
            response["artifacts"] = [
                {
                    "name": "report.bin",
                    "path": "report.bin",
                    "media_type": "application/octet-stream",
                }
            ]
        write_json(arguments[arguments.index("--output") + 1], response)

    monkeypatch.setattr(native, "run_bundle", run_native_bundle)
    monkeypatch.setattr(native, "_execute", execute)
    project = load_project(root, ROOT)
    if error:
        with pytest.raises(ValueError, match=error):
            build.build_application(project, repository=ROOT)
        assert envelopes == []
        assert not (root / ".pnms/last-build.json").exists()
        return

    result = build.build_application(project, repository=ROOT)

    assert result["checks"]["application"] == "passed"
    assert [request.get("operation") for request in envelopes] == ["predict", "refine"]
    location = Path(result["root"]) / result["bundle"]
    assert (
        read_json(location / "bundle.json")["startup_cases"]
        == helper.resolve_release(root)["startup_cases"]
    )

    manifest["ingress"]["operations"]["default"] = "refine"
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    request = root / "input.json"
    write_json(request, cases["cases"][0]["request"])
    monkeypatch.setattr(admission, "local_environment", lambda *_args: {})
    monkeypatch.setattr(admission, "verify_providers", lambda *_args, **_kwargs: None)
    args = cli.parser().parse_args(["run", str(root), "--input", str(request)])

    cli.execute(args)

    assert envelopes[-1].get("operation") == "predict"


@pytest.mark.parametrize(
    "schedule_queue",
    ["schedule", "schedule.customer", "custom.schedule", "customer:schedule"],
)
def test_legacy_worker_inputs_follow_the_preserved_pipeline(
    prepared,  # noqa: F811
    monkeypatch,
    schedule_queue,
):
    import yaml

    from pnms_app import build, native
    from pnms_app.common import read_json

    root = prepared["root"]
    legacy_module(ROOT, "native_workflow").init_native(root, force=True)
    path = root / "plugin.yaml"
    manifest = yaml.safe_load(path.read_text())
    stages = manifest["pipeline"]["stages"]
    stages[0]["queue"] = schedule_queue
    path.write_text(yaml.safe_dump(manifest, sort_keys=False))

    def run_bundle(_bundle, request, _output, **kwargs):
        values = read_json(request)["values"]
        return {"result": {"payload": {"values": [2 * value + 1 for value in values]}}}

    monkeypatch.setattr(native, "run_bundle", run_bundle)
    built = build.build_application(load_project(root, ROOT), repository=ROOT)
    location = Path(built["root"]) / built["bundle"]
    worker = read_json(location / "configuration/worker_runtime_config.json")

    assert [item["stream"] for item in worker["roles"]["scheduler"]["inputs"]] == [
        schedule_queue,
        "release",
    ]
    assert [item["stream"] for item in worker["roles"]["results"]["inputs"]] == [
        "results"
    ]
    assert worker["streams"] == [schedule_queue, "release", "results", "dlq"]
    assert worker["roles"]["scheduler"]["config"]["max_batch_size"] == 1
    sealed = read_json(location / "configuration/plugin/plugin.yaml")
    assert sealed["pipeline"]["stages"] == stages


@pytest.mark.parametrize("template", ["tensor", "cpp"])
@pytest.mark.parametrize(
    "directory_first", [True, False], ids=["directory-first", "file-first"]
)
def test_legacy_build_seals_only_declared_plugin_readiness_files(
    prepared,  # noqa: F811
    monkeypatch,
    template,
    directory_first,
):
    import yaml

    from pnms_app import build, bundle, native
    from pnms_app.common import read_json

    root = prepared["root"]
    legacy_module(ROOT, "native_workflow").init_native(
        root, template=template, force=True
    )
    path = root / "plugin.yaml"
    manifest = yaml.safe_load(path.read_text())
    data_checks = [
        {"path": "data", "kind": "dir"},
        {"path": "data/probe.txt", "kind": "file"},
    ]
    if not directory_first:
        data_checks.reverse()
    checks = [
        *data_checks,
        {"path": "  readiness.txt  ", "kind": " file "},
        {"path": "data/optional.txt", "required": False},
        {"path": "absent.txt", "required": False},
        {"path": "/runtime/probe", "kind": "file"},
        {"path": "plugin.yaml", "kind": "file"},
    ]
    manifest["developer"]["readiness"]["paths"] = checks
    path.write_text(yaml.safe_dump(manifest))
    (root / "data").mkdir()
    (root / "readiness.txt").write_bytes(b"required readiness bytes")
    (root / "data/probe.txt").write_bytes(b"required probe bytes")
    (root / "data/optional.txt").write_bytes(b"optional readiness bytes")
    (root / "data/unrelated.txt").write_bytes(b"other source bytes")

    def run_bundle(_bundle, request, _output, **kwargs):
        values = read_json(request)["values"]
        return {"result": {"payload": {"values": [2 * value + 1 for value in values]}}}

    monkeypatch.setattr(native, "run_bundle", run_bundle)
    built = build.build_application(load_project(root, ROOT), repository=ROOT)
    location = Path(built["root"]) / built["bundle"]
    plugin = location / "configuration/plugin"
    assert (
        read_json(plugin / "plugin.yaml")["developer"]["readiness"]["paths"] == checks
    )
    assert (plugin / "readiness.txt").read_bytes() == b"required readiness bytes"
    assert (plugin / "data/probe.txt").read_bytes() == b"required probe bytes"
    assert (plugin / "data/optional.txt").read_bytes() == b"optional readiness bytes"
    assert not (plugin / "data/unrelated.txt").exists()
    assert not (plugin / "absent.txt").exists()
    assert {
        "configuration/plugin/readiness.txt",
        "configuration/plugin/data/probe.txt",
    } <= {item["path"] for item in bundle.verify(location)["files"]}


@pytest.mark.parametrize(
    "check",
    [
        {"path": "absent.txt"},
        {"path": "data", "kind": "dir"},
        {"path": "../outside.txt", "required": False},
        {"path": "data/link.txt"},
        {"path": "plugin.yaml", "kind": "dir"},
        {"path": r"C:\runtime\probe"},
        {"path": "data/C:probe"},
        {"path": "plugin.yaml/", "kind": "file"},
    ],
)
def test_legacy_build_rejects_unpackageable_plugin_readiness_paths(
    prepared,  # noqa: F811
    monkeypatch,
    check,
):
    import yaml

    from pnms_app import build, native

    root = prepared["root"]
    legacy_module(ROOT, "native_workflow").init_native(root, force=True)
    path = root / "plugin.yaml"
    manifest = yaml.safe_load(path.read_text())
    manifest["developer"]["readiness"]["paths"] = [check]
    path.write_text(yaml.safe_dump(manifest))
    (root / "data").mkdir()
    (root / "data/probe.txt").write_bytes(b"readiness bytes")
    if check["path"] == "data/link.txt":
        try:
            (root / "data/link.txt").symlink_to("probe.txt")
        except OSError:
            pytest.skip("source symlinks are unavailable")
    monkeypatch.setattr(
        native,
        "run_bundle",
        lambda *args, **kwargs: pytest.fail(
            "invalid readiness path reached the runner"
        ),
    )

    with pytest.raises(ValueError, match="readiness path"):
        build.build_application(load_project(root, ROOT), repository=ROOT)


@pytest.mark.parametrize("queue", ["custom.schedule ", " custom.schedule", "", 7])
def test_legacy_check_rejects_invalid_schedule_queue(tmp_path, capsys, queue):
    import yaml

    from pnms_app import cli

    root = tmp_path / "existing-native"
    legacy_module(ROOT, "native_workflow").init_native(root)
    path = root / "plugin.yaml"
    manifest = yaml.safe_load(path.read_text())
    manifest["pipeline"]["stages"][0]["queue"] = queue
    path.write_text(yaml.safe_dump(manifest, sort_keys=False))

    assert cli.main(["check", str(root), "--config-only"]) == 2
    assert (
        "native schedule queue must be a nonempty string without surrounding whitespace"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "stage_index,field,value,diagnostic",
    [
        (2, "queue", "results.customer", "native worker requires.*results.*queue"),
        (2, "id", "customer_results", "native worker requires.*results.*stage"),
        (2, "next", "schedule", "native worker requires.*terminal.*results"),
        (0, "queue", "release", "schedule queue.*reserved.*release"),
        (0, "queue", "results", "schedule queue.*reserved.*results"),
        (0, "queue", "dlq", "schedule queue.*reserved.*dlq"),
        (0, "queue", "schedule:grp", "schedule queue.*:grp"),
    ],
)
def test_legacy_unsupported_worker_pipeline_is_rejected_before_compilation(
    prepared,  # noqa: F811
    monkeypatch,
    stage_index,
    field,
    value,
    diagnostic,
):
    import yaml

    from pnms_app import build, model, native
    from pnms_app.common import read_json

    root = prepared["root"]
    legacy_module(ROOT, "native_workflow").init_native(root, force=True)

    def run_bundle(_bundle, request, _output, **kwargs):
        values = read_json(request)["values"]
        return {"result": {"payload": {"values": [2 * value + 1 for value in values]}}}

    monkeypatch.setattr(native, "run_bundle", run_bundle)
    project = load_project(root, ROOT)
    built = build.build_application(project, repository=ROOT)
    previous = (root / ".pnms/last-build.json").read_bytes()
    path = root / "plugin.yaml"
    manifest = yaml.safe_load(path.read_text())
    stages = manifest["pipeline"]["stages"]
    stages[stage_index][field] = value
    if field == "id":
        stages[1]["next"] = value
    path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    original = files(root)

    def unexpected_compilation(*args, **kwargs):
        pytest.fail("unsupported native pipeline reached compilation")

    monkeypatch.setattr(model, "build_models", unexpected_compilation)
    monkeypatch.setattr(native, "build_workflow", unexpected_compilation)

    with pytest.raises(ValueError, match=diagnostic):
        build.build_application(load_project(root, ROOT), repository=ROOT)

    assert files(root) == original
    assert (root / ".pnms/last-build.json").read_bytes() == previous
    assert build.last_build(project)["build_id"] == built["build_id"]


def test_legacy_frozen_execution_needs_no_authored_files(prepared):  # noqa: F811
    import shutil
    from pnms_app import build

    built = build.build_application(prepared, repository=ROOT)
    root = prepared["root"]
    for path in root.iterdir():
        if path.name != ".pnms":
            shutil.rmtree(path) if path.is_dir() else path.unlink()

    frozen = load_project(root, ROOT, require_sources=False)

    assert frozen["runtime"] == "cpp" and frozen["name"] == "app"
    assert build.last_build(frozen)["build_id"] == built["build_id"]
    assert build.last_build(frozen)["bundle_digest"] == built["bundle_digest"]


@pytest.mark.parametrize("alias", ["omitted", "primary", "secondary"])
@pytest.mark.parametrize("authored_deadlines", [False, True])
def test_legacy_tensor_alias_and_deadlines_survive_build_and_deployment(
    prepared,  # noqa: F811
    monkeypatch,
    tmp_path,
    alias,
    authored_deadlines,
):
    import copy
    import shutil

    import yaml

    from pnms_app import build, bundle, model, native
    from pnms_app.common import read_json, write_json

    root = prepared["root"]
    helper = legacy_module(ROOT, "native_workflow")
    helper.init_native(root, force=True)
    manifest_path, release_path = root / "plugin.yaml", root / "release.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    release = yaml.safe_load(release_path.read_text())
    mapping = manifest["configuration"]["native"]["tensor_adapter"]
    if alias == "omitted":
        mapping.pop("model_alias")
    elif alias == "secondary":
        mapping["model_alias"] = alias
        mapping["inputs"]["secondary_input"] = mapping["inputs"].pop("input")
        mapping["outputs"]["secondary_output"] = mapping["outputs"].pop("output")
        shutil.copytree(root / "model", root / "secondary")
        selected = read_json(root / "secondary/model-build.json")
        selected.update(
            input_names=["secondary_input"], output_names=["secondary_output"]
        )
        write_json(root / "secondary/model-build.json", selected)
        release["models"] = {
            "primary": {"project": release.pop("model_project")},
            "secondary": {"project": "secondary/model-build.json"},
        }
        fixtures = read_json(root / "fixtures/self-test.json")
        fixtures["secondary"] = copy.deepcopy(fixtures["primary"])
        for category, before, after in (
            ("inputs", "input", "secondary_input"),
            ("expected_outputs", "output", "secondary_output"),
        ):
            fixtures["secondary"][category][after] = fixtures["secondary"][
                category
            ].pop(before)
        write_json(root / "fixtures/self-test.json", fixtures)
    if authored_deadlines:
        release["runtime"] = {
            "request_timeout_seconds": 1800,
            "drain_timeout_seconds": 90,
            "startup_timeout_seconds": 900,
        }
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    release_path.write_text(yaml.safe_dump(release, sort_keys=False))
    original = files(root)
    managed = helper.resolve_release(root)
    project = load_project(root, ROOT)

    original_models = model.build_models

    def compiled_models(project, output, **kwargs):
        result = original_models(project, output, **kwargs)
        if alias == "secondary":
            primary = result["models"]["primary"]
            target = output / "secondary"
            shutil.copytree(primary["output_root"], target)
            package = target / "model/backends/aoti"
            selected = read_json(package / "model.json")
            selected["inputs"][0]["name"] = "secondary_input"
            selected["outputs"][0]["name"] = "secondary_output"
            write_json(package / "model.json", selected)
            result["models"]["secondary"] = {
                **primary,
                "output_root": str(target),
                "package": str(package),
            }
        return result

    def run_bundle(_bundle, request, _output, **kwargs):
        values = read_json(request)["values"]
        return {"result": {"payload": {"values": [2 * value + 1 for value in values]}}}

    monkeypatch.setattr(model, "build_models", compiled_models)
    monkeypatch.setattr(native, "run_bundle", run_bundle)
    built = build.build_application(project, repository=ROOT)
    location = Path(built["root"]) / built["bundle"]
    deployment = bundle.materialize_deployment(
        location,
        tmp_path / "deployment",
        artifact_root=tmp_path / "artifacts",
        input_cache=tmp_path / "inputs",
    )

    assert deployment["workflow"]["tensor_adapter"] == managed["adapter_config"]
    assert deployment["startup_cases"] == managed["startup_cases"]
    for key in (
        "request_timeout_seconds",
        "drain_timeout_seconds",
        "startup_timeout_seconds",
    ):
        assert deployment[key] == managed["runtime"][key]
    assert all(files(root)[name] == digest for name, digest in original.items())


@pytest.mark.parametrize(
    "field",
    ["request_timeout_seconds", "drain_timeout_seconds", "startup_timeout_seconds"],
)
@pytest.mark.parametrize("invalid", [0, -1, 7201, True, 1.5, "900"])
def test_legacy_adoption_validates_authored_deadlines(tmp_path, field, invalid):
    import yaml

    root = tmp_path / "existing-native"
    legacy_module(ROOT, "native_workflow").init_native(root)
    path = root / "release.yaml"
    release = yaml.safe_load(path.read_text())
    release["runtime"] = {field: invalid}
    path.write_text(yaml.safe_dump(release, sort_keys=False))

    with pytest.raises(ValueError, match=rf"runtime\.{field}.*1 through 7200"):
        load_project(root, ROOT)


def test_legacy_native_image_paths_are_sealed_for_container_launch(
    prepared,  # noqa: F811
    monkeypatch,
):
    import yaml

    from pnms_app import build, bundle, native
    from pnms_app.common import read_json

    root = prepared["root"]
    legacy_module(ROOT, "native_workflow").init_native(root, force=True)
    profile = root / "release.yaml"
    release = yaml.safe_load(profile.read_text())
    runtime_paths = {
        "artifact_root": "/outputs/customer/results",
        "input_cache": "/outputs/.cache/customer",
    }
    release["runtime"] = runtime_paths
    profile.write_text(yaml.safe_dump(release, sort_keys=False))

    def run_bundle(_bundle, request, _output, **kwargs):
        values = read_json(request)["values"]
        return {"result": {"payload": {"values": [2 * value + 1 for value in values]}}}

    monkeypatch.setattr(native, "run_bundle", run_bundle)
    project = load_project(root, ROOT)
    built = build.build_application(project, repository=ROOT)
    location = Path(built["root"]) / built["bundle"]
    bundle.verify(location, built["bundle_digest"])

    assert (
        read_json(location / "bundle.json")["container_runtime_paths"] == runtime_paths
    )
    assert not set(runtime_paths) & project["serve"].keys()


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("artifact_root", "/outputs", "dedicated directory under /outputs"),
        ("artifact_root", "/other/workflow", "dedicated directory under /outputs"),
        ("artifact_root", "/outputs/../workflow", "absolute Linux container path"),
        ("input_cache", "C:/cache", "absolute Linux container path"),
    ],
)
def test_legacy_native_adoption_validates_runtime_paths(
    tmp_path, field, value, message
):
    import yaml

    root = tmp_path / "existing-native"
    legacy_module(ROOT, "native_workflow").init_native(root)
    profile = root / "release.yaml"
    release = yaml.safe_load(profile.read_text())
    release["runtime"] = {field: value}
    profile.write_text(yaml.safe_dump(release, sort_keys=False))

    with pytest.raises(ValueError, match=rf"runtime\.{field}.*{message}"):
        load_project(root, ROOT)
