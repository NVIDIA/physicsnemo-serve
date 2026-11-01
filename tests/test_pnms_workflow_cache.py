"""Exercise attempt-local workflow compilation with real CMake."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "application-cli/src"))
from pnms_app import native  # noqa: E402
from pnms_app.common import file_identity  # noqa: E402


COMPILER_TEST_ENV_VARS = (
    "CC",
    "CXX",
    "CUDACXX",
    "CUDAHOSTCXX",
    "CFLAGS",
    "CXXFLAGS",
    "CPPFLAGS",
    "CL",
    "_CL_",
    "CUDAFLAGS",
    "LDFLAGS",
    "SOURCE_DATE_EPOCH",
    "CPATH",
    "CPLUS_INCLUDE_PATH",
    "C_INCLUDE_PATH",
    "COMPILER_PATH",
    "GCC_EXEC_PREFIX",
    "LIBRARY_PATH",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "CMAKE_PREFIX_PATH",
    "CMAKE_TOOLCHAIN_FILE",
    "CMAKE_GENERATOR",
    "CMAKE_GENERATOR_PLATFORM",
    "CMAKE_GENERATOR_TOOLSET",
    "CMAKE_OSX_ARCHITECTURES",
    "SDKROOT",
    "MACOSX_DEPLOYMENT_TARGET",
    "CUDA_HOME",
    "CUDAToolkit_ROOT",
    "TENSORRT_ROOT",
)


def compile_attempt(fixture, name, **options):
    return native.build_workflow(
        fixture.project,
        fixture.root / name,
        repository=fixture.repository,
        sdk_prefix=fixture.sdk,
        python=Path(sys.executable),
        backend="mock",
        **options,
    )


def write_sdk_config(prefix, marker):
    directory = prefix / "lib/cmake/PhysicsNeMoInference"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "PhysicsNeMoInferenceConfig.cmake").write_text(
        "add_library(PhysicsNeMoInference::runtime INTERFACE IMPORTED)\n"
        "set_property(TARGET PhysicsNeMoInference::runtime PROPERTY "
        f'INTERFACE_COMPILE_DEFINITIONS [[SDK_MARKER="{marker}"]])\n'
    )
    (directory / "PhysicsNeMoInferenceConfigVersion.cmake").write_text(
        'set(PACKAGE_VERSION "0.1.0")\nset(PACKAGE_VERSION_COMPATIBLE TRUE)\n'
    )
    return directory


@pytest.fixture
def cmake_workflow(tmp_path, monkeypatch, request):
    if not shutil.which("cmake"):
        pytest.skip("CMake is required for workflow build checks")
    compiler = next(
        (name for name in ("cl", "c++", "clang++", "g++") if shutil.which(name)),
        None,
    )
    ninja = shutil.which("ninja")
    generator = (
        getattr(request, "param", None)
        or os.environ.get("PNMS_TEST_CMAKE_GENERATOR")
        or ("Ninja" if ninja else "Unix Makefiles")
    )
    if generator == "Unix Makefiles":
        if sys.platform == "win32" or not shutil.which("make"):
            pytest.skip("Unix Makefiles requires make on a Unix host")
    elif not ninja:
        pytest.skip("Ninja is required for the selected CMake generator")
    if compiler is None:
        pytest.skip("A C++ compiler is required for workflow build checks")
    monkeypatch.setenv("CXX", compiler)
    monkeypatch.setenv("CMAKE_GENERATOR", generator)

    repository = tmp_path / "repository"
    source = repository / "native-inference/workflows/runtime"
    source.mkdir(parents=True)
    sdk = tmp_path / "workflow-sdk"
    write_sdk_config(sdk, "selected")
    (tmp_path / "app").mkdir()
    (source / "runner.cpp").write_text(
        "void emit_marker(); int main() { emit_marker(); }\n"
    )
    fixture = SimpleNamespace(
        root=tmp_path,
        project={"root": tmp_path / "app"},
        repository=repository,
        sdk=sdk,
    )

    def build_marker(attempt, expected, **options):
        result = compile_attempt(fixture, attempt, **options)
        completed = subprocess.run(
            [result["runner"]], check=True, capture_output=True, text=True
        )
        actual = completed.stdout.strip()
        if isinstance(expected, Path):
            assert Path(actual).resolve() == expected
        elif callable(expected):
            expected(actual)
        else:
            assert actual == expected
        return result

    def configure(target, *, project_dependencies=None):
        if project_dependencies is not None:
            fixture.project.setdefault("workflow", {})["dependencies"] = (
                project_dependencies
            )
        (source / "CMakeLists.txt").write_text(
            """cmake_minimum_required(VERSION 3.21)
project(GeneratedWorkflow LANGUAGES CXX)
if(CMAKE_GENERATOR STREQUAL "Ninja Multi-Config")
  # Shared GENERATED sources can have order-only edges for other configurations.
  set(CMAKE_CROSS_CONFIGS all)
endif()
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
if(APPLE)
  set(CMAKE_INSTALL_RPATH "@loader_path/../lib")
elseif(UNIX)
  set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib")
endif()
"""
            + target
            + """add_executable(pnms-native-run runner.cpp)
target_link_libraries(pnms-native-run PRIVATE physicsnemo_workflow)
install(TARGETS physicsnemo_workflow pnms-native-run RUNTIME DESTINATION bin
        LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)
"""
        )

    return source, configure, build_marker


def command_records(log):
    return [
        json.loads(line)["command"]
        for line in log.read_text().splitlines()
        if line.startswith('{"command": ')
    ]


def assert_fresh_build(result):
    log = Path(result["build_log"])
    configured, compiled, installed = command_records(log)
    build = str(log.parent / "build")
    assert configured[:2] == ["cmake", "-S"]
    assert configured[4] == build
    assert not any(argument.startswith("--trace") for argument in configured)
    assert compiled[:3] == ["cmake", "--build", build]
    assert installed[:3] == ["cmake", "--install", build]
    assert compiled[3:5] == installed[3:5] == ["--config", "Release"]
    assert result["reused"] is False
    assert "cache" not in result
    assert result["compatibility"]["workflow_binary"] == file_identity(
        result["library"]
    )


def test_workflow_links_selected_sdk_despite_ambient_package_root(
    cmake_workflow, tmp_path, monkeypatch
):
    source, configure, build_marker = cmake_workflow
    ambient = tmp_path / "ambient sdk"
    write_sdk_config(ambient, "ambient")
    monkeypatch.setenv("PhysicsNeMoInference_ROOT", str(ambient))
    configure(
        "find_package(PhysicsNeMoInference 0.1 CONFIG REQUIRED)\n"
        "add_library(physicsnemo_workflow SHARED workflow.cpp)\n"
        "target_link_libraries(physicsnemo_workflow PRIVATE PhysicsNeMoInference::runtime)\n"
    )
    (source / "workflow.cpp").write_text(
        "#include <cstdio>\nvoid emit_marker() { std::puts(SDK_MARKER); }\n"
    )

    result = build_marker("pinned-sdk", "selected")
    assert result["sdk_prefix"] == str((tmp_path / "workflow-sdk").resolve())


def test_workflow_stops_before_build_if_cmake_falls_back_to_ambient_sdk(
    cmake_workflow, tmp_path, monkeypatch
):
    source, _, _ = cmake_workflow
    ambient = tmp_path / "ambient sdk"
    write_sdk_config(ambient, "ambient")
    monkeypatch.setenv("PhysicsNeMoInference_ROOT", str(ambient))
    sdk = tmp_path / "workflow-sdk"
    (
        sdk / "lib/cmake/PhysicsNeMoInference/PhysicsNeMoInferenceConfigVersion.cmake"
    ).write_text("set(PACKAGE_VERSION_UNSUITABLE TRUE)\n")
    # Use the real project up to find_package, before any SDK target is compiled.
    shutil.copy2(
        ROOT / "native-inference/workflows/runtime/CMakeLists.txt",
        source / "CMakeLists.txt",
    )
    attempt = tmp_path / "rejected-sdk"
    with pytest.raises(RuntimeError, match="native workflow command failed"):
        native.build_workflow(
            {"root": tmp_path / "app"},
            attempt,
            repository=tmp_path / "repository",
            sdk_prefix=sdk,
            python=Path(sys.executable),
            backend="mock",
        )
    log = attempt / "build.log"
    assert "CMake selected a different PhysicsNeMoInference SDK" in log.read_text()
    assert len(command_records(log)) == 1


def test_repeat_build_uses_its_own_install_and_ignores_old_cache(cmake_workflow):
    source, configure, build_marker = cmake_workflow
    configure("add_library(physicsnemo_workflow SHARED workflow.cpp)\n")
    (source / "workflow.cpp").write_text(
        '#include <cstdio>\nvoid emit_marker() { std::puts("compiled"); }\n'
    )
    root = source.parents[3]
    legacy = root / "app/.pnms/cache/workflows/legacy/seal.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("older workflow cache")
    first = build_marker("first", "compiled")
    second = build_marker("second", "compiled")
    assert_fresh_build(first)
    assert_fresh_build(second)
    assert first["install_root"] != second["install_root"]
    assert list(legacy.parent.parent.iterdir()) == [legacy.parent]
    assert legacy.read_text() == "older workflow cache"


@pytest.mark.parametrize("configure_seed", [False, True])
def test_generated_header_reads_current_opaque_input(
    cmake_workflow, tmp_path, configure_seed
):
    source, configure, build_marker = cmake_workflow
    marker = tmp_path / "opaque.txt"
    configure(
        'set(header "${CMAKE_CURRENT_BINARY_DIR}/generated/marker.hpp")\n'
        + ('configure_file(seed.hpp "${header}" COPYONLY)\n' if configure_seed else "")
        + """add_custom_target(codegen
  COMMAND "${CMAKE_COMMAND}" "-Doutput=${header}" -P "${CMAKE_CURRENT_SOURCE_DIR}/generate.cmake"
  BYPRODUCTS "${header}" VERBATIM)
add_library(physicsnemo_workflow SHARED workflow.cpp)
add_dependencies(physicsnemo_workflow codegen)
target_include_directories(physicsnemo_workflow PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
"""
    )
    if configure_seed:
        (source / "seed.hpp").write_text('#define MARKER "configure seed"\n')
    (source / "generate.cmake").write_text(
        f'file(READ "{marker.as_posix()}" marker)\n'
        r'file(WRITE "${output}" "#define MARKER \"${marker}\"\n")' + "\n"
    )
    (source / "workflow.cpp").write_text(
        '#include "marker.hpp"\n#include <cstdio>\n'
        "void emit_marker() { std::puts(MARKER); }\n"
    )
    marker.write_text("first")
    first = build_marker("first", "first")
    marker.write_text("second")
    second = build_marker("second", "second")
    assert_fresh_build(first)
    assert_fresh_build(second)
    assert not (tmp_path / "app/.pnms/cache/workflows").exists()


def test_install_script_can_update_a_compile_input_after_compilation(cmake_workflow):
    source, configure, build_marker = cmake_workflow
    configure(
        "add_library(physicsnemo_workflow SHARED workflow.cpp)\n"
        'install(SCRIPT "post-compile.cmake")\n'
    )
    header = source / "marker.hpp"
    header.write_text('#define MARKER "before installation"\n')
    (source / "post-compile.cmake").write_text(
        f'file(WRITE "{header.as_posix()}" "#define MARKER \\"after installation\\"\\n")\n'
        'file(WRITE "${CMAKE_INSTALL_PREFIX}/hook-ran.txt" "installed")\n'
    )
    (source / "workflow.cpp").write_text(
        '#include "marker.hpp"\n#include <cstdio>\n'
        "void emit_marker() { std::puts(MARKER); }\n"
    )
    for name, marker in (
        ("first", "before installation"),
        ("second", "after installation"),
    ):
        result = build_marker(name, marker)
        assert_fresh_build(result)
        assert (
            Path(result["install_root"]) / "hook-ran.txt"
        ).read_text() == "installed"


@pytest.mark.parametrize(
    ("stage", "commands"),
    [("build", ["-S", "--build"]), ("install", ["-S", "--build", "--install"])],
)
def test_workflow_failure_keeps_attempt_diagnostics(
    cmake_workflow, tmp_path, stage, commands
):
    source, configure, build_marker = cmake_workflow
    target = "add_library(physicsnemo_workflow SHARED workflow.cpp)\n"
    if stage == "install":
        target += 'install(CODE [[message(FATAL_ERROR "install marker")]])\n'
    configure(target)
    (source / "workflow.cpp").write_text(
        '#error "build marker"\n' if stage == "build" else "void emit_marker() {}\n"
    )
    with pytest.raises(RuntimeError, match="native workflow command failed") as error:
        build_marker("failed", "")
    attempt = tmp_path / "failed"
    log = attempt / "build.log"
    assert str(log) in str(error.value)
    assert f"{stage} marker" in log.read_text()
    assert [parts[1] for parts in command_records(log)] == commands
    assert not (attempt / "compatibility.json").exists()
    assert not (tmp_path / "app/.pnms/cache/workflows").exists()

    configure("add_library(physicsnemo_workflow SHARED workflow.cpp)\n")
    (source / "workflow.cpp").write_text(
        '#include <cstdio>\nvoid emit_marker() { std::puts("retry"); }\n'
    )
    assert_fresh_build(build_marker("retry", "retry"))


def test_existing_workflow_attempt_is_rejected(cmake_workflow, tmp_path):
    source, configure, build_marker = cmake_workflow
    configure("add_library(physicsnemo_workflow SHARED workflow.cpp)\n")
    (source / "workflow.cpp").write_text(
        '#include <cstdio>\nvoid emit_marker() { std::puts("first"); }\n'
    )
    first = build_marker("existing", "first")
    log = Path(first["build_log"])
    commands = command_records(log)
    with pytest.raises(FileExistsError, match="existing"):
        build_marker("existing", "first")
    assert command_records(log) == commands


@pytest.mark.parametrize(
    ("dependencies", "message"),
    [
        ("input", r"workflow\.dependencies must list"),
        ([1], r"workflow\.dependencies must list"),
        (["../outside"], "relative and contained"),
        (["missing"], "missing artifact"),
    ],
)
def test_declared_dependencies_are_validated_before_cmake(
    cmake_workflow,
    tmp_path,
    dependencies,
    message,
):
    _, configure, build_marker = cmake_workflow
    configure(
        "add_library(physicsnemo_workflow SHARED workflow.cpp)\n",
        project_dependencies=dependencies,
    )
    with pytest.raises(ValueError, match=message):
        build_marker("invalid", "")
    assert not (tmp_path / "invalid/build.log").exists()


def test_authored_path_project_resolves_declared_dependencies_from_project_root(
    cmake_workflow,
    tmp_path,
):
    source, configure, _ = cmake_workflow
    configure("add_library(physicsnemo_workflow SHARED workflow.cpp)\n")
    (source / "workflow.cpp").write_text(
        '#include <cstdio>\nvoid emit_marker() { std::puts("workflow"); }\n'
    )
    project = tmp_path / "app"
    (project / "inputs").mkdir()
    (project / "inputs/header.hpp").write_text("declared external source input")
    (project / "pnms.yaml").write_text(
        "workflow:\n  dependencies: [inputs, inputs/header.hpp]\n"
    )
    result = native.build_workflow(
        project / "pnms.yaml",
        tmp_path / "path-project",
        repository=tmp_path / "repository",
        sdk_prefix=tmp_path / "workflow-sdk",
        python=Path(sys.executable),
        backend="mock",
    )
    assert_fresh_build(result)


def test_configure_failure_keeps_json_diagnostic(cmake_workflow, tmp_path):
    _, configure, build_marker = cmake_workflow
    diagnostic = (
        '{"cmd":"set","args":["bad dependency metadata"],"file":"CMakeLists.txt"}'
    )
    configure(
        f"message([[{diagnostic}]])\n"
        'message(FATAL_ERROR [[{"version":"bad dependency metadata"}]])\n'
    )

    with pytest.raises(RuntimeError, match="native workflow command failed") as error:
        build_marker("failed", "")

    log = Path(str(error.value).split("diagnostics: ", 1)[1])
    assert log.is_relative_to(tmp_path)
    contents = log.read_text()
    assert diagnostic in contents.splitlines()
    assert '  {"version":"bad dependency metadata"}' in contents
