"""Compose the unchanged Model Builder CLI without importing ML dependencies.

Every invocation owns its input capture and its locks. Original projects are
never passed to a command that can publish a model-build.lock.json.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
import uuid

from . import bundle, container
from .common import AppError, parse_json, run_local_compiler
from .compatibility import PROBE as _PROVIDER_PROBE
from .gpu import launch_binding
from .native import sdk_configurations, tensorrt_library_directories


class ModelError(ValueError):
    """A model preparation or delegated execution failed; evidence is retained."""


_PROBE = """
import importlib.metadata as metadata
import hashlib, json, platform, re, sys
from pathlib import Path
import torch
file_hashes = {}
def fingerprint(paths):
    records = {}
    for label, path in sorted(paths, key=lambda item: item[0]):
        if not path.is_file():
            continue
        target = path.resolve()
        if target not in file_hashes:
            digest = hashlib.sha256()
            with target.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            file_hashes[target] = dict(sha256=digest.hexdigest(), size_bytes=target.stat().st_size)
        records[label] = file_hashes[target]
    encoded = json.dumps(records, sort_keys=True, separators=(',', ':')).encode()
    return dict(sha256=hashlib.sha256(encoded).hexdigest(), file_count=len(records))

torch_root = Path(torch.__file__).resolve().parent
torch_files = [(path.relative_to(torch_root).as_posix(), path)
               for name in ('lib', 'include') for path in (torch_root / name).rglob('*')]
distributions = list(metadata.distributions())
versions = sorted((re.sub(r'[-_.]+', '-', dist.metadata['Name']).lower(), dist.version)
                  for dist in distributions if dist.metadata.get('Name'))
trt_files = []
for dist in distributions:
    name = re.sub(r'[-_.]+', '-', dist.metadata.get('Name', '')).lower()
    if name.startswith('tensorrt'):
        for relative in dist.files or []:
            if '.so' in relative.name or relative.suffix in ('.dll', '.dylib', '.pyd', '.h', '.hpp'):
                trt_files.append((name + '/' + str(relative), Path(dist.locate_file(relative))))
if len(sys.argv) > 2 and sys.argv[2]:
    trt_root = Path(sys.argv[2])
    for directory, patterns in [('include', ('Nv*.h', 'Nv*.hpp')),
                                ('lib', ('libnvinfer*', 'libnvonnxparser*', 'libnvparsers*')),
                                ('lib64', ('libnvinfer*', 'libnvonnxparser*', 'libnvparsers*'))]:
        for pattern in patterns:
            for path in (trt_root / directory).rglob(pattern):
                trt_files.append(('sdk/' + path.relative_to(trt_root).as_posix(), path))
dependencies = dict(distributions=versions, torch=fingerprint(torch_files),
                    tensorrt=fingerprint(trt_files))
if any((json.loads(dist.read_text('direct_url.json') or '{}').get('dir_info') or {}).get('editable')
       for dist in distributions):
    dependencies['editable'] = True
trt = None
if len(sys.argv) > 1 and sys.argv[1] == 'tensorrt':
    import tensorrt
    trt = tensorrt.__version__
else:
    for distribution in ('tensorrt', 'tensorrt-cu12', 'tensorrt-cu13'):
        try:
            trt = metadata.version(distribution)
            break
        except metadata.PackageNotFoundError:
            pass
gpus = []
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    gpus.append(dict(name=p.name, uuid=str(getattr(p, 'uuid', '')),
                     major=p.major, minor=p.minor, total_memory=p.total_memory))
print(json.dumps(dict(python=platform.python_version(), torch=torch.__version__,
    cuda=torch.version.cuda, tensorrt=trt, torch_root=str(torch_root),
    libc=platform.libc_ver(), machine=platform.machine(), system=platform.system(),
    cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI), dependencies=dependencies, gpus=gpus)))
"""
_AOTI_COMPILER_PROBE = """
import hashlib, json, os, shutil, sys

# Compiler discovery can install GCC when this option is enabled. Leave that
# to the exporter, and avoid reusing a package without a compiler identity.
if sys.platform == 'linux' and os.getenv('TORCH_INDUCTOR_INSTALL_GXX'):
    print('null')
    sys.exit()

from torch._inductor.cpp_builder import get_compiler_version_info, get_cpp_compiler

compiler = get_cpp_compiler()
version = get_compiler_version_info(compiler)
identity = None
if executable := shutil.which(compiler):
    digest = hashlib.sha256()
    with open(executable, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    identity = dict(command=compiler, sha256=digest.hexdigest())
    # MSVC can exit unsuccessfully for both of Inductor's version flags.
    if version.strip('_ '):
        identity['version'] = version
print(json.dumps(identity))
"""
_SKIP = {"build", "builds", "dist", "env", "venv", "node_modules", "__pycache__"}


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _source_revision(repository, selected=None):
    source = selected or os.environ.get("PNMS_SOURCE_SHA")
    if source is None:
        source = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True
        ).strip()
    if not isinstance(source, str) or not re.fullmatch(r"[a-f0-9]{40}", source):
        raise ModelError("model compilation source requires a full Git revision")
    return source


def _compilation_source(output):
    receipt = json.loads((output / "compilation-source.json").read_text())
    source = receipt.get("source_sha") if isinstance(receipt, dict) else None
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema_version") != 1
        or not isinstance(source, str)
        or not re.fullmatch(r"[a-f0-9]{40}", source)
    ):
        raise ModelError(
            "model compilation source receipt is invalid; rebuild the model"
        )
    return source


def _inventory(root, *, sdk=False):
    records = {}
    sdk_root = root.resolve() if sdk else None
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        record = {}
        if path.is_symlink():
            if not sdk:
                raise ModelError(f"Unexpected symlink in model output: {path}")
            try:
                target = path.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise ModelError(
                    f"Unexpected symlink in model output: {path}"
                ) from error
            if not target.is_relative_to(sdk_root):
                raise ModelError(f"Unexpected symlink in model output: {path}")
            record["symlink"] = os.readlink(path)
            # Inventory a lib/lib64 alias once. The walk visits the target by its
            # physical path.
            if (
                path.parent == root
                and target.parent == sdk_root
                and {path.name, target.name} == {"lib", "lib64"}
                and target.is_dir()
            ):
                records[name] = record
                continue
            if not target.is_file():
                raise ModelError(f"Unexpected symlink in model output: {path}")
            path = target
        if path.is_file():
            record.update(sha256=_hash(path), size_bytes=path.stat().st_size)
            records[name] = record
    return records


def _executable(value, label):
    # resolve() would turn a venv python symlink into the global interpreter.
    path = Path(value).expanduser().absolute()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ModelError(f"{label} must be an executable file: {path}")
    return path


def _python(value):
    return _executable(value or sys.executable, "Selected Python")


def _run(command, evidence, *, runner, environment=None, cwd=None):
    evidence.mkdir(parents=True, exist_ok=True)
    command = [str(part) for part in command]
    if runner is None:
        runner = run_local_compiler if command[0] == "cmake" else subprocess.run
    _write(
        evidence / "command.json",
        {"command": command, "cwd": str(cwd) if cwd else None},
    )
    try:
        completed = runner(
            command,
            cwd=cwd,
            env=environment or dict(os.environ),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        (evidence / "stderr.log").write_text(str(exc) + "\n")
        raise ModelError(
            f"Could not launch {command[0]}: {exc}; evidence: {evidence}"
        ) from exc
    (evidence / "stdout.log").write_text(completed.stdout or "")
    (evidence / "stderr.log").write_text(completed.stderr or "")
    return completed


def _json_command(
    command,
    evidence,
    *,
    statuses,
    runner,
    environment=None,
    cwd=None,
    parse_result=json.loads,
):
    # The local Model Builder launcher delegates to executor subprocesses.
    completed = _run(
        command,
        evidence,
        runner=run_local_compiler if runner is None else runner,
        environment=environment,
        cwd=cwd,
    )
    try:
        result = parse_result(completed.stdout or "")
    except (TypeError, ValueError) as exc:
        raise ModelError(
            f"Builder returned invalid JSON (exit {completed.returncode}): {exc}; "
            f"evidence: {evidence}"
        ) from exc
    if not isinstance(result, dict) or result.get("schema_version") != 1:
        raise ModelError(f"Unsupported Model Builder JSON result; evidence: {evidence}")
    _write(evidence / "result.json", result)
    if completed.returncode or result.get("status") not in statuses:
        messages = "; ".join(
            str(item.get("message", item)) for item in result.get("diagnostics", [])
        )
        raise ModelError(
            f"Model Builder {result.get('stage', 'execution')} failed: "
            f"{messages or result.get('status')}; evidence: {evidence}"
        )
    return result


def _aoti_compiler_identity(context, evidence, runner):
    completed = _run(
        [context["python"], "-c", _AOTI_COMPILER_PROBE],
        evidence,
        runner=runner,
        environment=context["process_env"],
    )
    if completed.returncode:
        return None
    try:
        identity = json.loads(completed.stdout)
    except ValueError:
        return None
    return identity if isinstance(identity, dict) else None


def _builder(repository, python):
    launcher = repository / "native-inference/pnms-model-builder"
    if not launcher.is_file():
        raise ModelError(f"Model Builder checkout launcher is missing: {launcher}")
    return [str(python), str(launcher)]


def _selected_gpu(gpus, requested, environment):
    # Torch exposes the UUID payload; CUDA_VISIBLE_DEVICES and nvidia-smi need
    # NVIDIA's GPU- prefix. Preserve full GPU-/MIG- identifiers verbatim.
    gpus = [dict(item) for item in gpus]
    for item in gpus:
        if re.fullmatch(
            r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}",
            item.get("uuid", ""),
        ):
            item["uuid"] = "GPU-" + item["uuid"]
    visible = environment.get("CUDA_VISIBLE_DEVICES")
    allocation = (
        [part.strip() for part in visible.split(",")] if visible is not None else None
    )
    if not gpus:
        raise ModelError(
            "No CUDA GPU is visible in the selected Python environment; check CUDA/driver and allocation."
        )
    if requested is None:
        if len(gpus) != 1:
            raise ModelError(
                "Several GPUs are visible; select one with --gpu (logical index or allocated UUID)."
            )
        index = 0
    else:
        selector = str(requested).removeprefix("cuda:")
        if selector.isdecimal():
            index = int(selector)
        else:
            matches = [
                i
                for i, item in enumerate(gpus)
                if item.get("uuid") == selector
                or (allocation and i < len(allocation) and allocation[i] == selector)
            ]
            if len(matches) != 1:
                raise ModelError("--gpu must select one of the allocated visible GPUs.")
            index = matches[0]
        if index >= len(gpus):
            raise ModelError("--gpu index is outside the allocated visible GPUs.")
    record = dict(gpus[index])
    binding = (
        allocation[index]
        if allocation and index < len(allocation)
        else record.get("uuid") or str(index)
    )
    if binding in ("", "-1"):
        raise ModelError("Selected CUDA allocation is disabled.")
    record.update(
        binding=binding,
        logical_index=index,
        architecture=f"sm{record['major']}{record['minor']}",
    )
    return record


def _sdk_configuration(prefix):
    matches = sdk_configurations(prefix)
    if not matches:
        raise ModelError(
            f"Installed SDK development files are missing under {prefix}; "
            "a physicsnemo-infer executable alone is not a development SDK."
        )
    if len(matches) > 1:
        raise ModelError(
            f"Multiple PhysicsNeMoInference SDK configurations under {prefix}."
        )
    config = matches[0]
    library_directory = config.parents[2]
    libraries = list(library_directory.glob("libphysicsnemo_inference.*"))
    if sys.platform == "win32":
        libraries.append(library_directory / "physicsnemo_inference.lib")
    if not (prefix / "include/physicsnemo/inference/runtime.hpp").is_file() or not any(
        path.is_file() for path in libraries
    ):
        raise ModelError(f"Installed SDK headers/libraries are missing under {prefix}.")
    return config


def _sdk_cxx_compiler(file_api, evidence):
    reply = file_api / "reply"
    try:
        (index_path,) = reply.glob("index-*.json")
        index = json.loads(index_path.read_text(encoding="utf-8"))
        toolchains_file = index["reply"]["toolchains-v1"]["jsonFile"]
        toolchains = json.loads((reply / toolchains_file).read_text(encoding="utf-8"))
        compiler = next(
            entry["compiler"]
            for entry in toolchains["toolchains"]
            if entry["language"] == "CXX"
        )
        identity = {key: compiler[key] for key in ("path", "id", "version")}
        if not all(
            isinstance(value, str) and value.strip() for value in identity.values()
        ):
            raise ValueError("incomplete C++ compiler identity")
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
        raise ModelError(
            "Native SDK configure did not provide C++ compiler path, ID and version "
            f"in the CMake toolchains-v1 reply; evidence: {evidence}, {reply}"
        ) from exc
    return identity


def _command_tokens(command):
    lexer = shlex.shlex(command, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    if os.name == "nt":
        # Windows compiler commands use native paths, not POSIX escapes.
        lexer.escape = ""
        lexer.quotes = '"'
    return list(lexer)


def _builder_source_identity(repository):
    source = repository / "native-inference"
    builder = source / "model-builder"
    paths = [
        source / "pnms-model-builder",
        builder / "pyproject.toml",
        builder / "toolchain.lock.json",
    ]
    paths += [
        path
        for name in ("src", "models")
        for path in (builder / name).rglob("*")
        if "__pycache__" not in path.parts and path.suffix not in (".pyc", ".pyo")
    ]
    return {
        path.relative_to(source).as_posix(): _hash(path)
        for path in sorted(paths)
        if path.is_file()
    }


def _driver(selected, output, runner, environment):
    if selected.get("uuid", "").startswith("MIG-") or " MIG " in selected.get(
        "name", ""
    ):
        raise ModelError(
            "MIG compilation targets are not supported yet; select a full allocated GPU."
        )
    executable = shutil.which("nvidia-smi", path=environment.get("PATH"))
    if not executable:
        raise ModelError(
            "nvidia-smi is required to verify the selected GPU driver and MIG mode. "
            "Install the NVIDIA driver utilities and make nvidia-smi available on PATH."
        )
    command = [
        executable,
        "--query-gpu=driver_version,mig.mode.current",
        "--format=csv,noheader",
        "--id=" + (selected.get("uuid") or selected["binding"]),
    ]
    completed = _run(command, output / "driver", runner=runner, environment=environment)
    if completed.returncode:
        raise ModelError(
            "Could not query the selected GPU with nvidia-smi. "
            f"Check the NVIDIA driver and GPU allocation; evidence: {output / 'driver'}"
        )
    fields = completed.stdout.strip().split(",")
    if len(fields) != 2 or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", fields[0].strip()):
        raise ModelError(f"Invalid GPU driver probe; evidence: {output / 'driver'}")
    selected.update(driver_version=fields[0].strip(), mig_mode=fields[1].strip())


def _cuda_environment(environment, settings):
    configured = environment.get("CUDACXX")
    search_path = environment.get("PATH", os.defpath)
    candidates = []
    arguments = []
    if configured:
        found = shutil.which(configured, path=search_path)
        if not found:
            try:
                command = _command_tokens(configured)
            except ValueError as error:
                raise ModelError(f"Invalid CUDACXX command: {error}") from error
            if command:
                executable, *arguments = command
                found = shutil.which(executable, path=search_path)
        if found:
            candidates.append(Path(found))
    else:
        for value in (
            settings.get("cuda_home"),
            environment.get("CUDA_HOME"),
            environment.get("CUDAToolkit_ROOT"),
            environment.get("CUDA_PATH"),
        ):
            if value:
                candidates.append(Path(value) / "bin/nvcc")
        found = shutil.which("nvcc", path=search_path)
        if found:
            candidates.append(Path(found))
        candidates.append(Path("/usr/local/cuda/bin/nvcc"))
    compiler = next(
        (path for path in candidates if path.is_file() and os.access(path, os.X_OK)),
        None,
    )
    if configured and compiler is None:
        raise ModelError(f"Configured CUDACXX is not executable: {configured}")
    if compiler:
        # A PATH tool directory may expose nvcc through a symlink. CUDA's
        # headers/libraries belong beside the real compiler, not that directory.
        # Torch/CMake also derives its toolkit prefix from CUDACXX itself.
        compiler = compiler.resolve()
        if not arguments:
            environment["CUDACXX"] = str(compiler)
        toolkit = (
            environment.get("CUDAToolkit_ROOT")
            or environment.get("CUDA_HOME")
            or environment.get("CUDA_PATH")
            or str(compiler.parent.parent)
        )
        environment.setdefault("CUDA_HOME", toolkit)
        environment.setdefault("CUDAToolkit_ROOT", toolkit)
        # Torch's legacy FindCUDA ignores the modern toolkit environment hints.
        environment.setdefault("CUDA_BIN_PATH", toolkit)
        return [str(compiler), *arguments]


def prepare_environment(
    project,
    output,
    *,
    repository,
    python=None,
    runtime=None,
    sdk_prefix=None,
    gpu=None,
    runner=None,
    before_compile=None,
):
    """Validate a selected environment, optionally prepare a managed venv/SDK."""
    output, repository = Path(output).absolute(), Path(repository).absolute()
    settings = project.get("build", {})
    selected_sdk = sdk_prefix or settings.get("sdk_prefix")
    if (
        not selected_sdk
        and project["backend"] == "tensorrt"
        and project.get("workflow", {}).get("template") == "transolver_surface"
    ):
        raise ModelError(
            "CFD TensorRT import uses provider-default-exact-v1. "
            "Set build.sdk_prefix to an installed PhysicsNeMoInference SDK built "
            "with -DPNMIR_ENABLE_TENSORRT_EXACT=ON so the Transolver runner can "
            "register the required TensorRT operators."
        )
    interpreter = _python(python or settings.get("python"))
    prefix = Path(selected_sdk or output / "sdk").expanduser().absolute()
    config = _sdk_configuration(prefix) if selected_sdk else None
    runtime_name = (
        "physicsnemo-infer.exe" if sys.platform == "win32" else "physicsnemo-infer"
    )
    selected_runtime = runtime or settings.get("runtime")
    if selected_sdk and not selected_runtime:
        selected_runtime = prefix / "bin" / runtime_name
    executable = (
        _executable(selected_runtime, "Native runtime") if selected_runtime else None
    )
    environment = dict(os.environ)
    # PNMS records the source revision itself. It is independent of SDK and model compilation.
    environment.pop("PNMS_SOURCE_SHA", None)
    environment.pop("PYTHONHOME", None)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    cuda_compiler = _cuda_environment(environment, settings)
    tensorrt_root = settings.get("tensorrt_root") or environment.get("TENSORRT_ROOT")
    loader_key = "PATH" if sys.platform == "win32" else "LD_LIBRARY_PATH"
    if tensorrt_root:
        root = Path(tensorrt_root).expanduser().resolve()
        tensorrt_root = environment["TENSORRT_ROOT"] = str(root)
        libraries = [str(path) for path in tensorrt_library_directories(root)]
        if environment.get(loader_key):
            libraries.append(environment[loader_key])
        environment[loader_key] = os.pathsep.join(libraries)
    managed = settings.get("venv")
    if managed:
        destination = Path(managed).expanduser().absolute()
        candidate = destination / (
            "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
        )
        if not destination.exists():
            command = _builder(repository, interpreter) + [
                "setup-env",
                str(destination),
                "--backend",
                project["backend"],
                "--json",
            ]
            for requirement in settings.get("requirements", []):
                command += ["--requirements", str(Path(project["root"]) / requirement)]
            if tensorrt_root:
                command += ["--tensorrt-root", tensorrt_root]
            if settings.get("tensorrt_cuda_major"):
                command += [
                    "--tensorrt-cuda-major",
                    str(settings["tensorrt_cuda_major"]),
                ]
            if executable is not None:
                command += ["--runtime", str(executable)]
            _json_command(
                command,
                output / "setup",
                statuses={"complete"},
                runner=runner,
                environment=environment,
            )
        interpreter = _executable(candidate, "Managed venv Python")
    completed = _run(
        [
            interpreter,
            "-c",
            _PROBE,
            project["backend"],
            tensorrt_root or "",
        ],
        output / "probe",
        runner=runner,
        environment=environment,
    )
    if completed.returncode:
        raise ModelError(
            "Selected Python environment cannot import the model dependencies. "
            "Install Model Builder export requirements into a venv or set build.venv "
            f"to prepare one; evidence: {output / 'probe'}"
        )
    try:
        stack = json.loads(completed.stdout)
        selected = _selected_gpu(stack.pop("gpus"), gpu, environment)
    except (ValueError, KeyError, TypeError) as exc:
        if isinstance(exc, ModelError):
            raise
        raise ModelError(
            f"Invalid native environment probe; evidence: {output / 'probe'}"
        ) from exc
    if project["backend"] == "tensorrt" and not stack.get("tensorrt"):
        raise ModelError(
            "TensorRT Python bindings are missing in the selected environment."
        )
    environment["CUDA_VISIBLE_DEVICES"] = selected["binding"]
    _driver(selected, output, runner, environment)
    stack["driver_version"] = selected["driver_version"]
    if cuda_compiler:
        completed = _run(
            [*cuda_compiler, "--version"],
            output / "tools/nvcc",
            runner=runner,
            environment=environment,
        )
        if completed.returncode:
            raise ModelError(
                f"CUDA compiler is not usable; evidence: {output / 'tools/nvcc'}"
            )
        stack["cuda_compiler_version"] = completed.stdout.strip()
    if before_compile is not None:
        before_compile({"kind": "local", "stack": stack, "gpu": selected})
    if not selected_sdk:
        cmake_evidence = output / "tools/cmake"
        cmake_version = _run(
            ["cmake", "--version"],
            cmake_evidence,
            runner=runner,
            environment=environment,
        )
        if cmake_version.returncode:
            raise ModelError(
                f"Native SDK requires a working cmake; evidence: {cmake_evidence}"
            )
        sdk_attempt = output
        build = output / "sdk-build"
        try:
            build.mkdir()
            occupied = prefix.exists() or prefix.is_symlink()
        except FileExistsError:
            occupied = True
        if occupied:
            # Preserve the old build tree, install and logs on an in-place retry.
            sdk_attempt = Path(mkdtemp(prefix="sdk-retry-", dir=output))
            toolchain_file = environment.get("CMAKE_TOOLCHAIN_FILE")
            if toolchain_file:
                # A build-relative toolchain file is an explicit user input.
                toolchain = build / Path(toolchain_file).expanduser()
                if toolchain.is_file():
                    environment["CMAKE_TOOLCHAIN_FILE"] = str(toolchain)
            build = sdk_attempt / "sdk-build"
            prefix = sdk_attempt / "sdk"
        file_api = build / ".cmake/api/v1"
        query = file_api / "query/toolchains-v1"
        query.parent.mkdir(parents=True, exist_ok=True)
        query.touch()
        build_configuration = "Release"
        command = [
            "cmake",
            "-S",
            repository / "native-inference/cpp-runtime",
            "-B",
            build,
            f"-DCMAKE_BUILD_TYPE={build_configuration}",
            "-DPNMIR_BUILD_TESTS=OFF",
            "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
            f"-DCMAKE_INSTALL_PREFIX={prefix}",
            f"-DPython3_EXECUTABLE={interpreter}",
            f"-DPNMIR_ENABLE_AOTI={'ON' if project['backend'] == 'aoti' else 'OFF'}",
            f"-DPNMIR_ENABLE_TENSORRT={'ON' if project['backend'] == 'tensorrt' else 'OFF'}",
            f"-DCMAKE_CUDA_ARCHITECTURES={selected['major']}{selected['minor']}",
        ]
        if project["backend"] == "tensorrt":
            if not tensorrt_root:
                raise ModelError(
                    "TensorRT needs full C++ headers/libraries; set build.tensorrt_root."
                )
            command += [f"-DPNMIR_TENSORRT_ROOT={tensorrt_root}"]
        for stage, command in (
            ("configure", command),
            (
                "compile",
                [
                    "cmake",
                    "--build",
                    build,
                    "--config",
                    build_configuration,
                    "--parallel",
                    "2",
                ],
            ),
            ("install", ["cmake", "--install", build, "--config", build_configuration]),
        ):
            evidence = sdk_attempt / stage
            result = _run(command, evidence, runner=runner, environment=environment)
            if result.returncode:
                raise ModelError(f"Native SDK {stage} failed; evidence: {evidence}")
            if stage == "configure":
                compiler = _sdk_cxx_compiler(file_api, evidence)
                stack["sdk_cxx_compiler"] = compiler
                # Keep the lock's compiler identity independent of install paths.
                stack["compiler"] = {
                    "cmake": cmake_version.stdout.strip(),
                    "cxx": f"{compiler['id']} {compiler['version']}",
                }
        config = _sdk_configuration(prefix)
    if executable is None:
        executable = _executable(prefix / "bin" / runtime_name, "Native runtime")
    loader = list(
        dict.fromkeys(
            [
                config.parents[2],
                prefix / "lib",
                prefix / "lib64",
                Path(stack["torch_root"]) / "lib",
            ]
        )
    )
    if sys.platform == "win32":
        loader.insert(0, prefix / "bin")
    environment[loader_key] = os.pathsep.join(map(str, loader)) + (
        os.pathsep + environment[loader_key] if environment.get(loader_key) else ""
    )
    stack["sdk_inventory"] = _inventory(prefix, sdk=True)
    stack["runtime_sha256"] = _hash(executable)
    stack["sdk_configuration_sha256"] = _hash(config)
    # A sealed compiled package is reusable only against the providers it was
    # verified with. Version strings alone do not identify rebuilt native libs.
    completed = _run(
        [interpreter, "-c", _PROVIDER_PROBE, executable],
        output / "providers",
        runner=runner,
        environment=environment,
    )
    if completed.returncode:
        raise ModelError(
            f"Cannot fingerprint native runtime providers; evidence: {output / 'providers'}"
        )
    try:
        providers = json.loads(completed.stdout)
        if providers.get("schema_version") != 1 or not isinstance(
            providers.get("system_libraries"), dict
        ):
            raise ValueError("invalid provider fingerprint")
    except (ValueError, TypeError, AttributeError) as exc:
        raise ModelError(
            f"Invalid native runtime provider fingerprint; evidence: {output / 'providers'}"
        ) from exc
    stack["native_providers"] = providers
    record = {
        "kind": "local",
        "python": str(interpreter),
        "runtime": str(executable),
        "sdk_prefix": str(prefix),
        "gpu": selected,
        "stack": stack,
        "native_environment": {
            key: environment[key]
            for key in (
                "CUDACXX",
                "CUDA_HOME",
                "CUDAToolkit_ROOT",
                "CUDA_BIN_PATH",
                "TENSORRT_ROOT",
                loader_key,
            )
            if key in environment
        },
    }
    _write(output / "environment.json", record)
    return {**record, "process_env": environment}


def is_model_builder_attempt(path):
    # Both project formats retain these receipts in automatically named attempts.
    return (
        re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}", path.name) is not None
        and not path.is_symlink()
        and (path / "execution.json").is_file()
        and (path / "project/model-build.json").is_file()
    )


def _regular(path):
    path = Path(path).expanduser().absolute()
    if path.is_symlink() or not path.is_file():
        raise ModelError(f"Model input must be a regular file: {path}")
    return path


def _capture(path, destination, backend, profile=None, *, snapshot_roots=None):
    """Capture path-bearing authoring inputs, retaining original configuration."""

    def source_path(path):
        if snapshot_roots is None:
            return path
        authored, snapshot = snapshot_roots
        if path.is_relative_to(authored):
            relative = path.relative_to(authored)
            depth = 0
            for index, part in enumerate(relative.parts):
                if part == ".." and depth == 0:
                    # Resolve the escape from the authored root, even if a
                    # directory in the live application has since vanished.
                    if not snapshot.joinpath(*relative.parts[:index]).is_dir():
                        raise ModelError(f"Model input has an invalid parent: {path}")
                    path = authored.parent.joinpath(*relative.parts[index + 1 :])
                    break
                depth += -1 if part == ".." else 1
            else:
                return snapshot / relative
        # An external parent may be an alias for the application tree.
        # Preserve the final component so _regular can reject symlinks.
        canonical = path.parent.resolve() / path.name
        if canonical.is_relative_to(authored):
            return snapshot / canonical.relative_to(authored)
        return canonical

    path = Path(path).expanduser().absolute()
    if source_path(path).is_dir():
        path /= "model-build.json"
    project_source = _regular(source_path(path))
    try:
        original_bytes = project_source.read_bytes()
        document = parse_json(original_bytes.decode("utf-8"), wire_integers=False)
        if not isinstance(document, dict):
            raise ValueError("expected a JSON object")
    except (OSError, ValueError) as exc:
        raise ModelError(f"Cannot read model project {path}: {exc}") from exc
    format_version = document.get("format_version")
    profile = profile or document.get("default_profile")
    profiles = document.get("profiles", {})
    if profile is not None and profile not in profiles:
        raise ModelError(f"Unknown model profile: {profile}")
    for name in profiles:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ModelError(f"Invalid model profile name: profiles/{name}")
    selected = profiles.get(profile, {})
    selected_backends = selected.get("backends")
    if "backends" in selected and (
        not isinstance(selected_backends, list)
        or any(value not in ("aoti", "tensorrt") for value in selected_backends)
        or len(selected_backends) != len(set(selected_backends))
        or backend not in selected_backends
    ):
        raise ModelError(
            f"Application backend {backend} conflicts with model profile {profile}.backends"
        )
    # Without project constraints, the legacy recipe declares backend support.
    if format_version == 2 or "backends" in document or "backends" in selected:
        backends = selected.get("backends", document.get("backends", ["aoti"]))
        if not isinstance(backends, list) or backend not in backends:
            raise ModelError(
                f"Application backend {backend} is not declared by model project {path}"
            )
    if format_version == 1 and "recipe" in document:
        recipe_path = path.parent / Path(document["recipe"])
        try:
            recipe_source = _regular(source_path(recipe_path))
            recipe_bytes = recipe_source.read_bytes()
            recipe = parse_json(recipe_bytes.decode("utf-8"), wire_integers=False)
            if not isinstance(recipe, dict):
                raise ValueError("expected a JSON object")
        except (OSError, ValueError) as exc:
            raise ModelError(f"Cannot read model recipe {recipe_path}: {exc}") from exc
    destination.mkdir(parents=True)
    _write(destination / "original-model-build.json", document)
    original_lock = source_path(path.parent / "model-build.lock.json")
    if original_lock.exists():
        shutil.copyfile(
            _regular(original_lock), destination / "original-model-build.lock.json"
        )
    captured = json.loads(json.dumps(document))
    captured_profile = {}
    if profile is not None:
        captured_profile = captured["profiles"][profile]
        captured_profile["backends"] = [backend]
    identities = {}

    def copy(source, target):
        source = source.expanduser().absolute()
        selected_source = _regular(source_path(source))
        target.parent.mkdir(parents=True, exist_ok=True)
        before = _hash(selected_source)
        shutil.copyfile(selected_source, target)
        if _hash(target) != before or _hash(selected_source) != before:
            raise ModelError(f"Model input changed during capture: {source}")
        identities[str(source)] = {
            "sha256": before,
            "size_bytes": target.stat().st_size,
        }
        return str(target)

    def external(value, label):
        source = Path(value).expanduser()
        if not source.is_absolute():
            source = path.parent / source
        return copy(source, destination / "_inputs" / label / source.name)

    # Builder validates every section's schema, then resolves paths only after
    # the selected profile has replaced the corresponding base fields.
    for field in ("checkpoint", "toolchain_lock", "config", "assets", "runtime"):
        if field in captured_profile:
            section, label = captured_profile, f"profiles/{profile}"
        else:
            section, label = captured, "base"
        value = section.get(field)
        if (field in ("checkpoint", "toolchain_lock") and value) or (
            field == "config" and isinstance(value, str)
        ):
            section[field] = external(value, f"{label}/{field}")
        elif field == "assets" and isinstance(value, dict):
            for name in value:
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
                    raise ModelError(f"Invalid model asset name: {name}")
            section[field] = {
                name: external(asset, f"{label}/assets/{name}")
                for name, asset in value.items()
            }
        elif field == "runtime" and value:
            runtime = Path(value).expanduser()
            section[field] = str(
                runtime if runtime.is_absolute() else path.parent / runtime
            )
    if format_version == 2:
        output_setting = selected.get(
            "output_root", document.get("output_root", "builds")
        )
        if (
            not isinstance(output_setting, str)
            or not output_setting.strip()
            or "\0" in output_setting
        ):
            raise ModelError("Model output_root must be a nonempty path.")
        project_root = path.parent.resolve()
        output_root = project_root / Path(output_setting).expanduser()
        # Match Builder's path normalization while retaining any symlink leaf.
        if output_root.name in ("", ".."):
            output_root = output_root.resolve()
        else:
            output_root = output_root.parent.resolve() / output_root.name
        excluded = (
            output_root.relative_to(project_root)
            if output_root.is_relative_to(project_root)
            else None
        )
        output_section = captured_profile if "output_root" in selected else captured
        if "output_root" in output_section:
            output_section["output_root"] = (
                str(output_root) if excluded is None else excluded.as_posix()
            )

        roots = [document.get("adapter"), *document.get("source", [])]
        for selection in roots:
            if not isinstance(selection, str):
                raise ModelError(
                    "Model adapter/source paths must be relative project paths."
                )
            relative = Path(selection)
            if relative.is_absolute() or ".." in relative.parts:
                raise ModelError(
                    f"Model adapter/source must remain inside project: {selection}"
                )
            if excluded is not None and relative.is_relative_to(excluded):
                raise ModelError(
                    f"Model source selects an excluded output directory: {selection}"
                )
            source = source_path(path.parent / relative)
            cursor = project_source.parent
            for component in relative.parts:
                cursor /= component
                if cursor.is_symlink():
                    raise ModelError(
                        f"Model source must not include a symlink: {cursor}"
                    )
            if source.is_dir():
                (destination / relative).mkdir(parents=True, exist_ok=True)
                for directory, dirs, files in os.walk(source, followlinks=False):
                    directory = Path(directory)
                    member_dir = relative / directory.relative_to(source)
                    dirs[:] = [
                        name
                        for name in dirs
                        if not name.startswith(".")
                        and name not in _SKIP
                        and member_dir / name != excluded
                    ]
                    for name in dirs:
                        if (directory / name).is_symlink():
                            raise ModelError(
                                f"Model source contains a symlink: {directory / name}"
                            )
                    for name in files:
                        member = member_dir / name
                        if name.startswith(".") or name in _SKIP or member == excluded:
                            continue
                        if (directory / name).is_symlink():
                            raise ModelError(
                                f"Model source contains a symlink: {directory / name}"
                            )
                        if name.endswith(".py"):
                            copy(
                                path.parent / member,
                                destination / member,
                            )
            else:
                copy(path.parent / relative, destination / relative)
    elif format_version == 1 and "recipe" in document:
        recipe_hash = hashlib.sha256(recipe_bytes).hexdigest()
        identities[str(recipe_path)] = {
            "sha256": recipe_hash,
            "size_bytes": len(recipe_bytes),
        }
        for name in recipe.get("assets", {}):
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
                raise ModelError(f"Invalid model recipe asset name: {name}")
        recipe_root = destination / "recipe"
        for source in recipe_source.parent.rglob("*.py"):
            relative = source.relative_to(recipe_source.parent)
            if not any(
                part.startswith(".") or part in _SKIP for part in relative.parts
            ):
                copy(recipe_path.parent / relative, recipe_root / relative)
        relative_inputs = recipe.get("format_version") == 2
        recipe_target = recipe_root / recipe_source.name
        input_dir = "_inputs"
        if relative_inputs:
            while (
                input_dir == recipe_target.name.casefold()
                or (recipe_root / input_dir).exists()
            ):
                input_dir += "_"
        for label, item in [
            ("config", recipe.get("config")),
            ("checkpoint", recipe.get("checkpoint")),
            *[
                ("asset-" + name, value)
                for name, value in recipe.get("assets", {}).items()
            ],
        ]:
            if isinstance(item, dict) and item.get("path"):
                value = item["path"]
                if relative_inputs and (not isinstance(value, str) or "\\" in value):
                    raise ModelError(
                        f"Model recipe {label} requires a relative file path"
                    )
                source = Path(value)
                if relative_inputs:
                    if source.anchor or ".." in source.parts or not source.parts:
                        raise ModelError(
                            f"Model recipe {label} path must remain within the recipe directory"
                        )
                    cursor = recipe_source.parent
                    for component in source.parts[:-1]:
                        cursor /= component
                        if cursor.is_symlink():
                            raise ModelError(
                                f"Model recipe {label} path contains a symlink: {cursor}"
                            )
                target = Path(input_dir) / label / source.name
                copied = copy(
                    recipe_path.parent / source,
                    recipe_root / target,
                )
                item["path"] = target.as_posix() if relative_inputs else copied
        if _hash(recipe_source) != recipe_hash:
            raise ModelError(f"Model recipe changed during capture: {recipe_source}")
        _write(recipe_target, recipe)
        captured["recipe"] = (
            recipe_target.relative_to(destination).as_posix()
            if relative_inputs
            else str(recipe_target)
        )
    elif format_version != 1:
        raise ModelError("Model project requires format_version 1 or 2.")
    _write(destination / "model-build.json", captured)
    original_hash = hashlib.sha256(original_bytes).hexdigest()
    if _hash(project_source) != original_hash:
        raise ModelError(f"Model configuration changed during capture: {path}")
    identities[str(path)] = {"sha256": original_hash, "size_bytes": len(original_bytes)}
    _write(
        destination / "capture.json",
        {"source": str(path), "profile": profile, "inputs": identities},
    )
    return destination / "model-build.json", profile, identities


def build_models(
    project,
    output,
    *,
    repository,
    environment="local",
    python=None,
    runtime=None,
    sdk_prefix=None,
    gpu=None,
    runner=None,
    cache_dir=None,
    environment_check=None,
    environment_preflight=None,
    source_sha=None,
):
    return _models(
        project,
        output,
        repository=repository,
        operation="build",
        environment=environment,
        python=python,
        runtime=runtime,
        sdk_prefix=sdk_prefix,
        gpu=gpu,
        runner=runner,
        cache_dir=cache_dir,
        environment_check=environment_check,
        environment_preflight=environment_preflight,
        source_sha=source_sha,
    )


def check_models(
    project,
    output,
    *,
    repository,
    config_only=False,
    environment="local",
    python=None,
    runtime=None,
    sdk_prefix=None,
    gpu=None,
    runner=None,
):
    ingress = project.get("ingress")
    if ingress is not None:
        bundle.validate_native_ingress(ingress, Path(project["root"]), repository)
    return _models(
        project,
        output,
        repository=repository,
        operation="check",
        config_only=config_only,
        environment=environment,
        python=python,
        runtime=runtime,
        sdk_prefix=sdk_prefix,
        gpu=gpu,
        runner=runner,
    )


def _selected_package(release_root, backend):
    try:
        release = json.loads((release_root / "model-release.json").read_text())
        relative = Path(release["variants"][backend]["package"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ModelError(
            f"Model Builder release does not identify {backend}: {release_root}"
        ) from exc
    package = release_root / relative
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or package.is_symlink()
        or not package.resolve().is_relative_to(release_root.resolve())
        or not (package / "model.json").is_file()
    ):
        raise ModelError(
            f"Model Builder {backend} package is missing or outside its release: {package}"
        )
    return package


def _model_cache_seal(cache, identity):
    try:
        seal = json.loads((cache / "seal.json").read_text())
        if not isinstance(seal, dict):
            return None
        result = seal.get("result")
        if not isinstance(result, dict):
            return None
        artifacts = result.get("artifacts", {})
        if (
            seal.get("schema_version") == 2
            and seal["identity"] == identity
            and result.get("schema_version") == 1
            and result.get("status") == "complete"
            and isinstance(artifacts, dict)
            and isinstance(artifacts.get("package", "model"), str)
            and _inventory(cache / "output") == seal["inventory"]
            and seal.get("compilation_source_sha")
            == _compilation_source(cache / "output")
        ):
            return seal
    except (OSError, ValueError, KeyError):
        pass
    return None


def _relocated_model_result(result, staged_output, destination):
    output = result.get("output")
    package = result.get("artifacts", {}).get("package")
    if isinstance(output, str):
        original = Path(output)
    elif package:
        original = Path(package).parent
    else:
        return result
    if not original.is_absolute():
        return result

    # Version 2 seals retain the original Builder response. Publish updated
    # paths for the copied outputs without altering the compilation evidence.
    relocated = result.copy()
    if isinstance(output, str):
        relocated["output"] = str(destination)
    for section, outputs in (
        ("artifacts", {"package": "model", "graphs": "exported"}),
        (
            "reports",
            {
                "execution": "execution.json",
                "check": "check.json",
                "build": "build.json",
            },
        ),
    ):
        paths = result.get(section)
        if isinstance(paths, dict):
            relocated[section] = paths | {
                key: str(destination / relative)
                for key, relative in outputs.items()
                if paths.get(key) == str(original / relative)
                and (staged_output / relative).exists()
            }
    return relocated


def _models(
    project,
    output,
    *,
    repository,
    operation,
    environment,
    python,
    runtime,
    sdk_prefix,
    gpu,
    runner,
    config_only=False,
    cache_dir=None,
    environment_check=None,
    environment_preflight=None,
    source_sha=None,
):
    output, repository = Path(output).absolute(), Path(repository).absolute()
    compilation_source = (
        _source_revision(repository, source_sha) if operation == "build" else None
    )
    snapshot_roots = (
        (Path(project["_state_root"]).resolve(), Path(project["root"]).resolve())
        if "_state_root" in project
        else None
    )
    # Resolve profile/backend errors before any dependency probing or setup.
    captures = {}
    for alias, selection in project["models"].items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", alias):
            raise ModelError(f"Invalid model alias: {alias}")
        captures[alias] = _capture(
            selection["project"],
            output / "captures" / alias,
            project["backend"],
            selection.get("profile"),
            snapshot_roots=snapshot_roots,
        )
    if environment not in ("local", "container"):
        raise ModelError("Build environment must be local or container.")
    if environment == "container" and not config_only:
        return _container_models(
            project,
            output,
            captures,
            repository=repository,
            operation=operation,
            config_only=config_only,
            runtime=runtime,
            gpu=gpu,
            runner=container.run_owned if runner is None else runner,
            source_sha=compilation_source,
        )
    if config_only:
        context = {
            "kind": "local",
            "python": str(_python(python or project.get("build", {}).get("python"))),
            "process_env": dict(os.environ),
        }
        if runtime:
            context["runtime"] = str(runtime)
    else:

        def check_compilation_environment(environment):
            architecture = environment["gpu"]["architecture"]
            for alias, (captured, profile, _) in captures.items():
                document = parse_json(captured.read_text(encoding="utf-8"))
                selected = document.get("profiles", {}).get(profile, {})
                required = selected.get(
                    "required_gpu_arch", document.get("required_gpu_arch")
                )
                if required is not None and required != architecture:
                    raise ModelError(
                        f"Model {alias} requires GPU architecture {required}, "
                        f"but the selected GPU has {architecture}."
                    )
            if environment_preflight is not None:
                environment_preflight(environment)

        context = prepare_environment(
            project,
            output / "environment",
            repository=repository,
            python=python,
            runtime=runtime,
            sdk_prefix=sdk_prefix,
            gpu=gpu,
            runner=runner,
            before_compile=check_compilation_environment,
        )
    if environment_check is not None:
        environment_check(
            {key: value for key, value in context.items() if key != "process_env"}
        )
    dependencies = (context.get("stack") or {}).get("dependencies", {})
    cache_root = cache_dir or project.get("cache_dir")
    # An editable install can change its exported behavior without a version bump.
    if operation != "build" or dependencies.get("editable"):
        cache_root = None
    aoti_compiler = None
    if cache_root and project["backend"] == "aoti":
        aoti_compiler = _aoti_compiler_identity(
            context, output / "environment/tools/aoti-cxx", runner
        )
        if not aoti_compiler:
            cache_root = None
    results = {}
    builder_identity = _builder_source_identity(repository)

    def verify_builder_source():
        if _builder_source_identity(repository) != builder_identity:
            raise ModelError("Model Builder source changed during execution")

    for alias, (captured, profile, identities) in captures.items():
        destination = output / "model-builds" / alias
        evidence = output / "logs" / alias
        command = _builder(repository, context["python"]) + [
            operation,
            str(captured),
            "--json",
            "--executor",
            "local",
            "--backend",
            project["backend"],
        ]
        if profile:
            command += ["--profile", profile]
        if context.get("runtime"):
            command += ["--runtime", context["runtime"]]
        if not config_only:
            command += [
                "--device",
                "cuda:0",
                "--required-gpu-arch",
                context["gpu"]["architecture"],
                "--output",
                str(destination),
            ]
        else:
            command += ["--config-only"]
        if operation == "build":
            # Only the invocation-owned staged lock may be refreshed.
            command += ["--update-lock"]
        identity = {
            "inputs": identities,
            "builder": builder_identity,
            "backend": project["backend"],
            "profile": profile,
            "stack": context.get("stack"),
            "gpu": {
                key: value
                for key, value in context.get("gpu", {}).items()
                if key not in ("uuid", "binding", "logical_index")
            },
        }
        if operation == "build":
            # Adapters and exporter dependencies can read any inherited variable.
            identity["export_environment_sha256"] = _digest(context["process_env"])
        if aoti_compiler:
            identity["aoti_compiler"] = aoti_compiler
        key = _digest(identity)
        cache = Path(cache_root) / key if cache_root else None
        reused = False
        result = None
        if operation == "build" and cache:
            try:
                seal = _model_cache_seal(cache, identity)
                if seal and not destination.exists():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    # The builder needs an absent destination if cache reuse fails.
                    with TemporaryDirectory(
                        prefix=".model-cache-", dir=destination.parent
                    ) as staging:
                        staged_output = Path(staging) / "output"
                        shutil.copytree(cache / "output", staged_output)
                        if _inventory(staged_output) != seal["inventory"]:
                            raise ValueError("Model cache contents changed during copy")
                        relocated = _relocated_model_result(
                            seal["result"], staged_output, destination
                        )
                        verify_builder_source()
                        staged_output.rename(destination)
                        result = relocated
                        compilation_source_for_alias = seal["compilation_source_sha"]
                        reused = True
            except ModelError:
                raise
            except (OSError, ValueError, KeyError):
                pass
        if result is None:
            result = _json_command(
                command,
                evidence,
                statuses={"configuration-ok"}
                if config_only
                else {"complete"}
                if operation == "build"
                else {"checked"},
                runner=runner,
                environment=context["process_env"],
                cwd=captured.parent,
            )
            if operation == "build":
                verify_builder_source()
                compilation_source_for_alias = compilation_source
                _write(
                    destination / "compilation-source.json",
                    {"schema_version": 1, "source_sha": compilation_source_for_alias},
                )
        record = {
            "output_root": str(destination),
            "backend": project["backend"],
            "result": result,
            "project_capture": str(captured),
            "identity": key,
            "reused": reused,
        }
        if operation == "build":
            record["compilation_source_sha"] = compilation_source_for_alias
            package = Path(
                result.get("artifacts", {}).get("package", destination / "model")
            )
            if reused:
                package = destination / "model"
            if not package.is_dir() or not package.resolve().is_relative_to(
                destination.resolve()
            ):
                raise ModelError(
                    f"Model Builder did not produce a complete package under {destination}"
                )
            record["release_root"] = str(package)
            record["package"] = str(_selected_package(package, project["backend"]))
            if cache and not reused:
                cache.parent.mkdir(parents=True, exist_ok=True)
                staging = cache.with_name(cache.name + "." + uuid.uuid4().hex)
                staging.mkdir()
                shutil.copytree(destination, staging / "output")
                _write(
                    staging / "seal.json",
                    {
                        "schema_version": 2,
                        "identity": identity,
                        "compilation_source_sha": compilation_source_for_alias,
                        "result": result,
                        "inventory": _inventory(staging / "output"),
                    },
                )
                from .build import publication_lock

                # Explicit cache directories may be shared by multiple projects.
                with publication_lock({"root": cache.parent}):
                    # Another builder may have published while we compiled.
                    if _model_cache_seal(cache, identity):
                        shutil.rmtree(staging)
                    else:
                        if cache.exists():
                            cache.rename(
                                cache.with_name(
                                    cache.name + ".invalid." + uuid.uuid4().hex
                                )
                            )
                        try:
                            staging.rename(cache)
                        except OSError as error:
                            if (
                                error.errno not in (errno.EEXIST, errno.ENOTEMPTY)
                                and not isinstance(error, PermissionError)
                            ) or not _model_cache_seal(cache, identity):
                                raise
                            shutil.rmtree(staging)
        results[alias] = record
    return {
        "models": results,
        "environment": {k: v for k, v in context.items() if k != "process_env"},
    }


def _container_models(
    project,
    output,
    captures,
    *,
    repository,
    operation,
    config_only,
    runtime,
    gpu,
    runner,
    source_sha,
):
    """An outer launcher limits allocation; Builder remains in local mode."""
    settings = project.get("build", {})
    image = settings.get("builder_image")
    if not isinstance(image, str) or not (
        re.fullmatch(r"sha256:[0-9a-f]{64}", image)
        or re.fullmatch(r"[^\s]+@sha256:[0-9a-f]{64}", image)
    ):
        raise ModelError(
            "Container builds require immutable build.builder_image (digest or image ID)."
        )
    try:
        binding = launch_binding(
            gpu, os.environ, docker=True, auto_select_single_gpu=True
        )
    except AppError as error:
        raise ModelError(str(error)) from error
    sdk_prefix = container.native_sdk_prefix(settings)
    runtime = str(
        runtime or settings.get("runtime") or sdk_prefix / "bin/physicsnemo-infer"
    )
    command_prefix = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        f"device={binding}",
        *container.host_user_options(),
        "--mount",
        f"type=bind,src={output},dst={output}",
        "--mount",
        f"type=bind,src={repository},dst={repository},readonly",
        "--env",
        "CUDA_VISIBLE_DEVICES=0",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        image,
        "python3",
        str(repository / "native-inference/pnms-model-builder"),
    ]
    results = {}
    for alias, (captured, profile, _) in captures.items():
        destination = output / "model-builds" / alias
        command = command_prefix + [
            operation,
            str(captured),
            "--executor",
            "local",
            "--runtime",
            runtime,
            "--backend",
            project["backend"],
            "--device",
            "cuda:0",
            "--json",
        ]
        if profile:
            command += ["--profile", profile]
        if config_only:
            command += ["--config-only"]
        else:
            command += ["--output", str(destination)]
        if operation == "build":
            command += ["--update-lock"]
        result = _json_command(
            command,
            output / "logs" / alias,
            runner=runner,
            parse_result=container.result_document,
            statuses={"configuration-ok"}
            if config_only
            else {"complete"}
            if operation == "build"
            else {"checked"},
        )
        record = {
            "output_root": str(destination),
            "backend": project["backend"],
            "result": result,
            "project_capture": str(captured),
            "reused": False,
        }
        if operation == "build":
            record["compilation_source_sha"] = source_sha
            package = Path(
                result.get("artifacts", {}).get("package", destination / "model")
            )
            if not package.is_dir() or not package.is_relative_to(destination):
                raise ModelError(
                    f"Container Model Builder package is missing under {destination}"
                )
            record["release_root"] = str(package)
            record["package"] = str(_selected_package(package, project["backend"]))
            _write(
                destination / "compilation-source.json",
                {"schema_version": 1, "source_sha": source_sha},
            )
        results[alias] = record
    return {
        "models": results,
        "environment": {
            "kind": "container",
            "image": image,
            "gpu": {"binding": binding},
            "python": "python3",
            "runtime": runtime,
            "sdk_prefix": str(sdk_prefix),
        },
    }
