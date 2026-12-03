"""Resolve the lower-level CFD image's source and installed-library closure."""

import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "native-inference/deploy/Dockerfile.native"
PYTHON_HEREDOC = re.compile(
    r"^RUN python3 -(?P<inputs>[^\n]*?) <<'(?P<delimiter>[^'\n]+)'\n"
    r"(?P<script>.*?)^(?P=delimiter)$",
    re.MULTILINE | re.DOTALL,
)


def instructions(path=RECIPE):
    recipe = PYTHON_HEREDOC.sub("", path.read_text()).replace("\\\n", " ")
    return [
        line.split(None, 1)
        for line in recipe.splitlines()
        if line.strip() and not line.startswith("#")
    ]


def environment(stage):
    return dict(
        value.split("=", 1)
        for instruction, command in stage
        if instruction == "ENV"
        for value in shlex.split(command)
    )


@pytest.mark.parametrize("name", ["Dockerfile.native", "Dockerfile.workflow"])
def test_release_copies_current_cargo_outputs_with_inherited_target_dir(name):
    recipe = instructions(RECIPE.with_name(name))
    stages = [index for index, (op, _) in enumerate(recipe) if op == "FROM"]
    build = recipe[stages[0] : stages[1]]
    release = recipe[stages[-1] :]
    cargo_index, cargo_command = next(
        (index, command)
        for index, (op, command) in enumerate(build)
        if op == "RUN" and "cargo build" in command
    )
    # The qualified SDK base has this setting and stale /src/target binaries.
    build_env = {"CARGO_TARGET_DIR": "/tmp/pnms-service-target"}
    build_env.update(environment(build[:cargo_index]))
    cargo_args = shlex.split(cargo_command.split("cargo build", 1)[1])
    target = build_env["CARGO_TARGET_DIR"]
    for index, argument in enumerate(cargo_args):
        if argument == "--target-dir":
            target = cargo_args[index + 1]
        elif argument.startswith("--target-dir="):
            target = argument.split("=", 1)[1]
    target = PurePosixPath(target)
    assert target.is_absolute(), "Cargo release outputs need an absolute directory"
    binaries = ("inference_server", "native-worker", "worker-runtime")
    copied = {
        PurePosixPath(source).name: PurePosixPath(source)
        for op, command in release
        if op == "COPY"
        if (fields := shlex.split(command))[0] == "--from=native-build"
        for source in fields[1:-1]
        if PurePosixPath(source).name in binaries
    }
    assert copied == {name: target / "release" / name for name in binaries}, (
        "release binaries must come from the current Cargo build, not stale base outputs"
    )


def test_native_image_local_copy_sources_exist():
    missing = [
        source
        for instruction, command in instructions()
        if instruction == "COPY" and not command.startswith("--from=")
        for source in shlex.split(command)[:-1]
        if not (ROOT / source).exists()
    ]
    assert not missing, f"Docker COPY sources missing from release checkout: {missing}"


def test_standalone_image_installs_the_manual_http_driver_and_qualification_inputs(
    tmp_path,
):
    from qa.scripts.run_lepton_native_cfd import HTTP_DRIVER, PROFILE_PATH, REQUEST_PATH

    recipe = instructions()
    stages = [index for index, (op, _) in enumerate(recipe) if op == "FROM"]
    release = recipe[stages[-1] :]
    image_root = PurePosixPath("/opt/native-cfd-qa")
    assert str(image_root) in environment(release).get("PYTHONPATH", "").split(":")
    qa_root = tmp_path / "installed-qa"
    for op, value in release:
        if op != "COPY" or value.startswith("--from="):
            continue
        *sources, destination = shlex.split(value)
        target = PurePosixPath(destination)
        if not target.is_relative_to(image_root):
            continue
        local = qa_root / target.relative_to(image_root)
        for source in sources:
            path = ROOT / source
            if path.is_dir():
                shutil.copytree(
                    path,
                    local,
                    dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"),
                )
            else:
                output = local / path.name if destination.endswith("/") else local
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, output)

    verify_fixtures = """
from qa.native_inference.cfd_contract import validate_reference_request
from qa.scripts import run_native_cfd_reference
from qa.scripts import run_native_cfd_http_job as driver
from qa.scripts.cfd_parity_contract import read_json_object

def verify(args):
    validate_reference_request(read_json_object(args.profile), read_json_object(args.request))
    return 0

driver.run = verify
"""
    subprocess.run(
        [
            sys.executable,
            "-c",
            verify_fixtures + HTTP_DRIVER,
            PROFILE_PATH,
            REQUEST_PATH,
            "--reference",
            "/outputs/reference/fields.json",
            "--input-root",
            "/outputs/inputs",
            "--output",
            "/outputs/unit",
            "--run-id",
            "unit",
            "--image",
            "test/image",
            "--source-sha",
            "b" * 40,
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(qa_root)},
        check=True,
    )


def test_native_image_builds_and_carries_the_worker_workflow_host():
    recipe = instructions()
    stages = [index for index, (op, _) in enumerate(recipe) if op == "FROM"]
    build = recipe[stages[0] : stages[1]]
    release = recipe[stages[1] :]
    cargo = next(
        index
        for index, (op, command) in enumerate(build)
        if op == "RUN" and "cargo build" in command
    )
    build = build[:cargo]
    build_env = environment(build)
    include = build_env.get("NATIVE_WORKFLOW_INCLUDE")
    lib = build_env.get("NATIVE_WORKFLOW_LIB_DIR")
    assert include and lib, (
        "native-worker cpp requires installed workflow headers/library"
    )
    prefix = str(PurePosixPath(include).parent)
    assert PurePosixPath(lib).parent == PurePosixPath(prefix)

    # Follow the configured install to its copied source, rather than requiring a
    # particular temporary build directory or spelling of the COPY instruction.
    configured = []
    for index, (op, command) in enumerate(build):
        if op != "RUN":
            continue
        for match in re.finditer(r"cmake -S (\S+) -B (\S+)(.*?)(?=&&|$)", command):
            options = shlex.split(match[3])
            if f"-DCMAKE_INSTALL_PREFIX={prefix}" in options:
                configured.append((index, match[1], match[2], command))
    assert len(configured) == 1, "workflow install directory has no CMake producer"
    configure, source, build_dir, command = configured[0]
    assert f"cmake --build {build_dir}" in command
    assert f"cmake --install {build_dir}" in command
    copied_sources = [
        ROOT / fields[0]
        for op, value in build[:configure]
        if op == "COPY" and not value.startswith("--from=")
        if (fields := shlex.split(value))[-1].rstrip("/") == source.rstrip("/")
    ]
    assert any(
        (path / "include/physicsnemo/workflow/v1/host.hpp").is_file()
        for path in copied_sources
    ), "workflow CMake source must include the header consumed by native-worker"

    copies = [shlex.split(value) for op, value in release if op == "COPY"]
    assert any(
        fields == ["--from=native-build", prefix, prefix] for fields in copies
    ), "workflow library must survive the final stage"
    for stage in (build, release):
        assert lib in environment(stage).get("LD_LIBRARY_PATH", "").split(":"), (
            "workflow library must be discoverable while linking and serving"
        )


@pytest.mark.parametrize("backend", ["aoti", "tensorrt"])
def test_lower_level_image_manifest_routes_to_the_packaged_backend(tmp_path, backend):
    from test_native_release import _fixture, release

    inputs = _fixture(tmp_path, backend=backend)
    release.prepare_release(**inputs, backend=backend)
    context = inputs["output"]
    stock_manifest = (
        ROOT / "plugins/physicsnemo-cfd-transolver-native/plugin.yaml"
    ).read_bytes()
    manifest_path = tmp_path / "plugin.yaml"
    manifest_path.write_bytes(stock_manifest)
    deployment_path = context / "deployment.json"

    recipe = (context / "Dockerfile").read_text()
    step = next(
        (
            match
            for match in PYTHON_HEREDOC.finditer(recipe)
            if match["delimiter"] == "PY_CONFIGURE_BACKEND"
        ),
        None,
    )
    if step is not None:
        image_paths = {
            "/opt/physicsnemo-native/deployment.json": deployment_path,
            "/app/plugins/physicsnemo-cfd-transolver-native/plugin.yaml": manifest_path,
        }
        operands = [image_paths[path] for path in shlex.split(step["inputs"])]
        subprocess.run(
            [sys.executable, "-", *operands],
            input=step["script"],
            text=True,
            check=True,
        )

    deployment = json.loads(deployment_path.read_text())
    manifest = yaml.safe_load(manifest_path.read_bytes())
    executor = deployment["executor_class"]
    assert manifest["runtime"]["executor_class"] == executor
    (execute,) = (
        stage for stage in manifest["pipeline"]["stages"] if stage["phase"] == "execute"
    )
    assert execute["queue"] == f"execute.{executor}"
    if backend == "aoti":
        assert manifest_path.read_bytes() == stock_manifest
