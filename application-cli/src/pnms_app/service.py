"""Owned local HTTP service processes and immutable-image launches."""

from __future__ import annotations

import json
import hashlib
from contextlib import suppress
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, build_opener
import uuid

from . import bundle, gpu
from .common import cleanup_signals as _cleanup_signals
from .common import contained, read_json, require, stop_local_compiler, write_json


_local_urlopen = build_opener(ProxyHandler({})).open


_IMAGE_ENV_RESERVED = {
    "SOURCE_SHA",
    "RELEASE_IMAGE_DIGEST",
    "PORT",
    "SERVER_PORT",
    "HEALTH_PORT",
    "HEALTH_STUB_ENABLED",
    "HEALTH_STUB_PORT",
    "SCHEDULER_METRICS_PORT",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_DRIVER_CAPABILITIES",
    "REDIS_URL",
    "REDIS_STREAM_PREFIX",
    "STREAM_PREFIX",
    "INFERENCE_STREAM",
    "PREFETCH_STREAM",
    "USE_PREFETCH",
    "QUEUE_CONFIG",
    "WORKER_RUNTIME_CONFIG",
    "WORKER_PIPELINE_CONFIG",
    "WORKER_ROLE",
    "WORKERS",
    "WORKERS_PER_GPU",
    "WORKER_SCRIPT",
    "PLUGIN_DIR",
    "WORKFLOW_DIR",
    "ARTIFACT_DIR",
    "DEFAULT_OUTPUT_DIR",
    "INFERENCE_SERVER_BIN",
    "WORKER_RUNTIME_BIN",
    "RUNTIME_ENV_LAUNCHER_SCRIPT",
    "GPU_LAUNCHER_SCRIPT",
    "POD_NAMESPACE",
    "POD_NAME",
    "PATH",
    "PYTHONPATH",
    "PYTHONHOME",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "TENSORRT_ROOT",
}

# The worker registry is available inside the owned image, including images
# built before the CLI started checking for an execution worker.
_PYTHON_WORKER_PROBE = """
import json
import os
from pathlib import Path
import sys

import redis

sys.path.insert(0, '/app/scripts')
from plugin_runtime import load_plugin_manifest

manifest = load_plugin_manifest(Path('/opt/pnms/plugin/plugin.yaml'))
executors = {manifest['runtime']['executor_class'], *sys.argv[1:]}
pod = os.environ['POD_NAME']
with redis.Redis.from_url(
    os.environ.get('REDIS_URL') or 'redis://127.0.0.1:6379',
    socket_connect_timeout=0.5,
    socket_timeout=0.5,
) as client:
    for raw in client.hvals('gpu:registry'):
        try:
            worker = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(worker, dict):
            continue
        pid = worker.get('pid')
        executor = worker.get('executor_class')
        if (
            worker.get('pod') != pod
            or not isinstance(executor, str)
            or executor not in executors
            or worker.get('status') != 'available'
            or not worker.get('stream')
            or type(pid) is not int
            or pid <= 0
        ):
            continue
        try:
            argv = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\\x00')
        except OSError:
            continue
        if b'/app/scripts/inference_worker.py' in argv:
            executors.remove(executor)
            if not executors:
                raise SystemExit(0)
raise SystemExit(1)
"""


def image_environment_names(names):
    """Validate opt-in Docker environment names without reading their values."""
    selected = []
    for name in names:
        require(
            isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name),
            "--env accepts exported variable names only; use --env NAME",
        )
        protected_name = name.upper()
        require(
            protected_name not in _IMAGE_ENV_RESERVED
            and not protected_name.startswith(
                ("PNMS_", "NATIVE_", "PHYSICSNEMO_SERVE_")
            ),
            "--env cannot override launcher-owned identity or runtime variables",
        )
        require(name in os.environ, f"--env variable is not exported: {name}")
        if name not in selected:
            selected.append(name)
    return tuple(selected)


def _gpu_binding(project, built, *, docker=False):
    environment = built.get("environment", {})
    selector = project.get("gpu")
    inherited_cuda_selector = None
    if selector is None:
        inherited_cuda_selector = built.get("gpu_selector")
        selector = (
            inherited_cuda_selector
            if inherited_cuda_selector is not None
            else project.get("build", {}).get("gpu")
        )
    binding = gpu.launch_binding(
        selector,
        os.environ,
        docker=docker,
        cuda_ordinal=inherited_cuda_selector is not None,
        recorded=environment.get("gpu", {}).get("binding"),
        recorded_docker_device=environment.get("docker_device"),
        auto_select_single_gpu=True,
    )
    require(
        docker or binding.startswith("GPU-"),
        "Host admission requires a full GPU UUID; MIG targets are unsupported",
    )
    return binding


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def _available(port, *, host="127.0.0.1"):
    require(
        type(port) is int and 0 < port < 65536, "HTTP port must be between 1 and 65535"
    )
    # Winsock reuse can share a live listener; exclusive binding rejects it.
    # POSIX reuse allows restarts while closed connections remain in TIME_WAIT.
    option = getattr(socket, "SO_EXCLUSIVEADDRUSE", socket.SO_REUSEADDR)
    hosts = (host,)
    if sys.platform != "linux":
        # Winsock exclusive probes and macOS reuse can miss overlapping listeners.
        hosts = ("127.0.0.1", "0.0.0.0")
    for probe_host in hosts:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, option, 1)
            try:
                listener.bind((probe_host, port))
            except OSError as error:
                raise ValueError(
                    f"Port {port} is already in use; select another port"
                ) from error


def _outside_artifact(project, built, path, name):
    path = Path(path).resolve()
    artifact = (
        built["python"]["plugin_root"]
        if project["runtime"] == "python"
        else built["bundle"]
    )
    require(
        not path.is_relative_to((Path(built["root"]) / artifact).resolve()),
        f"{name} must be outside the selected build artifact: {path}",
    )
    return path


def _workspace(output):
    output = Path(output).resolve()
    require(
        not output.exists() or (output.is_dir() and not any(output.iterdir())),
        "Service requires a fresh empty workspace",
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "artifacts").mkdir()
    (output / "logs").mkdir()
    return output


def _identity(built, *, in_image=False):
    source = built["source_sha"]
    require(
        re.fullmatch(r"[a-fA-F0-9]{40}", source),
        "Build source must identify a full Git revision",
    )
    identity = {
        "SOURCE_SHA": source,
        "NATIVE_DEPLOYMENT_ID": os.environ.get(
            "NATIVE_DEPLOYMENT_ID", "pnms-" + uuid.uuid4().hex
        )
        if in_image
        else "pnms-" + uuid.uuid4().hex,
        "NATIVE_WORKER_SLOT": os.environ.get("NATIVE_WORKER_SLOT", "0")
        if in_image
        else "0",
    }
    image_config = os.environ.get("PNMS_IMAGE_CONFIG_DIGEST") if in_image else None
    if image_config:
        require(
            re.fullmatch(r"sha256:[a-f0-9]{64}", image_config),
            "Invalid Docker image configuration identity",
        )
        identity["PNMS_IMAGE_CONFIG_DIGEST"] = image_config
    elif in_image and os.environ.get("RELEASE_IMAGE_DIGEST"):
        image = os.environ["RELEASE_IMAGE_DIGEST"]
        require(
            re.fullmatch(r"[^\s@]+@sha256:[a-f0-9]{64}", image),
            "Invalid registry release identity",
        )
        identity["RELEASE_IMAGE_DIGEST"] = image
    return identity


def _process_environment(overrides):
    inherited = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "RELEASE_IMAGE_DIGEST",
            "PNMS_BUNDLE_DIGEST",
            "PNMS_IMAGE_CONFIG_DIGEST",
            "NATIVE_DEPLOYMENT_OPERATION_ID",
            "NATIVE_WORKFLOW_ONLY",
        }
    }
    return {**inherited, **overrides}


def plan_image(project, built, output, *, port=8080, env_names=()):
    env_names = image_environment_names(env_names)
    require(
        built.get("image"),
        "Run pnms build --image IMAGE before image serving, or use pnms serve --dev",
    )
    image = built["image"]["image_id"]
    require(
        re.fullmatch(r"sha256:[a-f0-9]{64}", image),
        "Image serving requires an immutable Docker image ID",
    )
    config_digest = built["image"].get("image_config_digest", "")
    require(
        re.fullmatch(r"sha256:[a-f0-9]{64}", config_digest),
        "Image serving requires the recorded Docker configuration digest; rebuild the image",
    )
    output = _outside_artifact(project, built, output, "Service output directory")
    needs_gpu = project["runtime"] == "cpp"
    settings = project.get("serve", {})
    drain = settings.get("drain_timeout_seconds", 60)
    startup = settings.get("startup_timeout_seconds", 300)
    if needs_gpu and built.get("adapter") == "transolver_surface":
        # The selected build already verified the bundle inventory.
        location = contained(built["root"], built["bundle"])
        descriptor = read_json(location / "bundle.json")
        deployment = read_json(contained(location, descriptor["workflow"]["config"]))
        drain = max(drain, deployment["drain_timeout_seconds"])
        # Schema-one CFD deployments use the native worker's fixed startup limit.
        startup = max(startup, 300)
    gpu_executors = None
    python_gpu_executor = None
    if project["runtime"] == "python":
        contents = built["image"].get("contents", {})
        kind = contents.get("device_kind")
        gpu_executors = contents.get("gpu_executor_classes")
        if kind is None:
            # Older receipts only carry the manifest resource defaults.
            resources = built.get("python", {}).get("resources") or {}
            defaults = resources.get("defaults") or {}
            needs_gpu = (
                defaults.get("device_kind") == "gpu"
                or (defaults.get("gpus_required") or 0) > 0
            )
        else:
            require(kind in ("cpu", "gpu"), "Invalid Python image device kind")
            needs_gpu = kind == "gpu"
        selector = project.get("gpu", project.get("build", {}).get("gpu"))
        if not needs_gpu and selector is not None:
            require(
                isinstance(gpu_executors, list),
                "Python image has no GPU executor metadata; rebuild with pnms build --image",
            )
            require(gpu_executors, "Python image has no enabled GPU executor")
            require(
                len(gpu_executors) == 1,
                "Python image has multiple GPU executors; enable one in the runtime base and rebuild the image",
            )
            python_gpu_executor = gpu_executors[0]
            needs_gpu = True
    selected = _gpu_binding(project, built, docker=True) if needs_gpu else None
    _available(port)
    output = _workspace(output)
    identity = _identity(built)
    identity.update(
        PNMS_IMAGE_CONFIG_DIGEST=config_digest,
        PORT="8080",
        SERVER_PORT="8080",
        HEALTH_STUB_ENABLED="false",
    )
    if selected is not None:
        identity["CUDA_VISIBLE_DEVICES"] = "0"
    elif gpu_executors:
        # CPU-primary images with an optional pool need explicit GPU selection.
        identity.update(CUDA_VISIBLE_DEVICES="-1", NVIDIA_VISIBLE_DEVICES="void")
    name = "pnms-" + uuid.uuid4().hex
    container_output = "/outputs"
    if project["runtime"] == "python":
        identity.update(
            POD_NAME=name,
            ARTIFACT_DIR=container_output,
            DEFAULT_OUTPUT_DIR=container_output,
        )
    require(
        "," not in str(output), "Docker service workspace paths cannot contain commas"
    )
    argv = [
        "docker",
        "run",
        "--detach",
        "--name",
        name,
        "--cidfile",
        str(output / "container.id"),
        "--publish",
        f"127.0.0.1:{port}:8080",
        "--mount",
        f"type=bind,source={output / 'artifacts'},target={container_output}",
    ]
    if selected is not None:
        argv.extend(["--gpus", "device=" + selected])
    for key, value in identity.items():
        argv.extend(["--env", f"{key}={value}"])
    for env_name in env_names:
        argv.extend(["--env", env_name])
    argv.append(image)
    plan = {
        "kind": "image",
        "runtime": project["runtime"],
        "output": str(output),
        "port": port,
        "url": f"http://127.0.0.1:{port}",
        "argv": argv,
        "container_name": name,
        "deployment_id": identity["NATIVE_DEPLOYMENT_ID"],
        "bundle_digest": built.get("bundle_digest"),
        "startup_timeout": startup,
        "shutdown_timeout": 2 * drain + 90,
    }
    if python_gpu_executor is not None:
        plan["python_gpu_executor"] = python_gpu_executor
    return plan


def plan_host(
    project, built, output, *, repository, port=8080, skip_build=False, in_image=False
):
    require(
        project["runtime"] == "cpp",
        "Python host serving uses the existing plugin development adapter",
    )
    output = _outside_artifact(project, built, output, "Service output directory")
    settings = project.get("serve", {})
    artifact_root = _outside_artifact(
        project,
        built,
        settings.get("artifact_root", output / "artifacts"),
        "Service artifact root",
    )
    input_cache = output / "cache"
    if in_image and "input_cache" in settings:
        input_cache = _outside_artifact(
            project, built, settings["input_cache"], "Service input cache"
        )
    binding = _gpu_binding(project, built)
    bind_host = "0.0.0.0" if in_image else "127.0.0.1"
    _available(port, host=bind_host)
    output = _workspace(output)
    location = Path(built["root"]) / built["bundle"]
    descriptor = read_json(location / "bundle.json")
    artifact_root.mkdir(parents=True, exist_ok=True)
    deployment = bundle.materialize_deployment(
        location, output, artifact_root=artifact_root, input_cache=input_cache
    )
    config_path = output / "deployment.json"
    runtime_path = location / "configuration/worker_runtime_config.json"
    runtime = read_json(runtime_path)
    redis_port = _free_port()
    prefix = runtime.get("stream_prefix", "physicsnemo:")
    identity = _identity(built, in_image=in_image)
    if not ({"PNMS_IMAGE_CONFIG_DIGEST", "RELEASE_IMAGE_DIGEST"} & identity.keys()):
        identity["PNMS_BUNDLE_DIGEST"] = built["bundle_digest"]
    loader_settings = built.get("loader_environment", {})
    if in_image:
        from .native import loader_environment

        explicit = [
            Path(item)
            for item in os.environ.get("PNMS_NATIVE_LIBRARY_DIRS", "").split(os.pathsep)
            if item
        ]
        # The image's selected runtime stack may need UCX/HPC or SDK libraries.
        # Host mode uses its recorded selected loader environment instead.
        explicit.extend(
            Path(item)
            for key in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
            for item in os.environ.get(key, "").split(os.pathsep)
            if item
        )
        tensorrt = os.environ.get("TENSORRT_ROOT") or os.environ.get(
            "PNMS_TENSORRT_ROOT"
        )
        if tensorrt:
            explicit.extend(Path(tensorrt) / suffix for suffix in ("lib", "lib64"))
        loader_settings = {
            key: value
            for key, value in loader_environment(
                python=Path(sys.executable),
                extra=(*explicit, location / "workflow/lib"),
            ).items()
            if key in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
        }
    environment = {
        **loader_settings,
        **identity,
        "CUDA_VISIBLE_DEVICES": binding,
        "PNMS_DEVICE_UUID": binding,
        "PORT": str(port),
        "SERVER_PORT": str(port),
        "PHYSICSNEMO_SERVE_BIND_HOST": bind_host,
        "REDIS_URL": f"redis://127.0.0.1:{redis_port}/0",
        "REDIS_STREAM_PREFIX": prefix,
        "INFERENCE_STREAM": prefix + "schedule",
        "NATIVE_DEPLOYMENT_CONFIG": str(config_path),
        "PHYSICSNEMO_SERVE_RUNTIME_ENVS_CONFIG": str(runtime_path),
        "WORKER_RUNTIME_CONFIG": str(runtime_path),
        "PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID": descriptor["name"],
        "PLUGIN_DIR": str(bundle.plugin_manifest_path(location, descriptor["name"])),
        "ARTIFACT_DIR": str(artifact_root),
        "DEFAULT_OUTPUT_DIR": str(artifact_root),
        "RUST_LOG": os.environ.get("RUST_LOG", "info"),
        "USE_PREFETCH": "false",
    }
    loader = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    environment[loader] = os.pathsep.join(
        filter(
            None,
            [
                str(location / "workflow/lib"),
                str(location / "workflow/lib64"),
                environment.get(loader),
            ],
        )
    )
    target = Path(project["root"]) / ".pnms/cache/server"
    binary_directory = target / "debug"
    if skip_build:
        binary_directory = Path(
            os.environ.get("PNMS_SERVICE_BIN_DIR", binary_directory)
        ).absolute()
    binaries = {
        name: binary_directory / name
        for name in ("inference_server", "worker-runtime", "native-worker")
    }
    build_environment = {
        **environment,
        "CARGO_TARGET_DIR": str(target),
        "NATIVE_WORKFLOW_INCLUDE": str(location / "workflow/include"),
        "NATIVE_WORKFLOW_LIB_DIR": str(location / "workflow/lib"),
        "PYO3_PYTHON": descriptor["environment"]["python"],
    }
    if descriptor.get("adapter") == "transolver_surface":
        build_environment.update(
            NATIVE_RUNNER_INCLUDE=str(location / "workflow/include"),
            NATIVE_RUNNER_LIB_DIR=str(location / "workflow/lib"),
        )
    else:
        build_environment["NATIVE_WORKFLOW_ONLY"] = "1"
    abi = descriptor["environment"].get("stack", {}).get("cxx11_abi")
    if type(abi) is bool:
        flags = os.environ.get("CXXFLAGS", "")
        explicit_abi = re.findall(r"_GLIBCXX_USE_CXX11_ABI=([01])", flags)
        require(
            not explicit_abi or all(value == str(int(abi)) for value in explicit_abi),
            "CXXFLAGS C++ ABI differs from the compiled workflow",
        )
        build_environment["CXXFLAGS"] = (
            flags + f" -D_GLIBCXX_USE_CXX11_ABI={int(abi)}"
        ).strip()
    processes = [
        {
            "name": "redis",
            "argv": [
                "redis-server",
                "--bind",
                "127.0.0.1",
                "--port",
                str(redis_port),
                "--save",
                "",
                "--appendonly",
                "no",
                "--maxmemory-policy",
                "noeviction",
            ],
            "env": {},
        },
        {
            "name": "native-worker",
            "argv": [str(binaries["native-worker"]), str(config_path)],
            "env": environment,
        },
    ]
    for role in ("scheduler", "results"):
        processes.append(
            {
                "name": role,
                "argv": [
                    str(binaries["worker-runtime"]),
                    "--role",
                    role,
                    "--config-path",
                    str(runtime_path),
                ],
                "env": {**environment, "HEALTH_PORT": str(_free_port())},
            }
        )
    processes.append(
        {
            "name": "inference_server",
            "argv": [str(binaries["inference_server"])],
            "env": environment,
        }
    )
    return {
        "kind": "host",
        "in_image": in_image,
        "runtime": "cpp",
        "output": str(output),
        "repository": str(repository),
        "port": port,
        "redis_port": redis_port,
        "url": f"http://127.0.0.1:{port}",
        "environment": environment,
        "processes": processes,
        "build_environment": build_environment,
        "build_argv": [
            "cargo",
            "build",
            "--manifest-path",
            str(Path(repository) / "Cargo.toml"),
            "-p",
            "inference_server",
            "-p",
            "worker-runtime",
            "-p",
            "native-worker",
            "--features",
            "native-worker/cpp",
        ],
        "binaries": [str(path) for path in binaries.values()],
        "skip_build": skip_build,
        "deployment_id": identity["NATIVE_DEPLOYMENT_ID"],
        "bundle_digest": built["bundle_digest"],
        "startup_timeout": deployment.get("startup_timeout_seconds", 300),
        "shutdown_timeout": 2 * deployment.get("drain_timeout_seconds", 60) + 30,
    }


def _check_children(processes):
    for name, child in processes:
        require(
            child.poll() is None,
            f"Service process {name} exited before shutdown; inspect its workspace log",
        )


def _stop(child, timeout):
    if child.poll() is not None:
        return
    try:
        child.terminate()
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            child.kill()
        child.wait(timeout=5)


def _supervise(plan):
    processes = []
    streams = []
    try:
        logs = Path(plan["output"]) / "logs"
        logs.mkdir(parents=True, exist_ok=True)

        def start(process, stream):
            return subprocess.Popen(
                process["argv"],
                env=_process_environment(process.get("env", {})),
                cwd=plan.get("repository"),
                text=True,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        worker_process = None
        worker_stream = None
        for process in plan["processes"]:
            stream = (logs / (process["name"] + ".log")).open("a", encoding="utf-8")
            streams.append(stream)
            child = start(process, stream)
            processes.append((process["name"], child))
            if process["name"] == "redis":
                _wait_redis(plan, child)
            elif process["name"] == "native-worker":
                worker_process, worker_stream = process, stream
                _wait_native_worker(plan, child)
            elif process["name"] == "scheduler":
                _wait_scheduler(plan, child, process["env"]["HEALTH_PORT"])
        _wait_ready(plan, processes)
        print(
            f"Service ready: {plan['url']}\nLogs: {logs}", file=sys.stderr, flush=True
        )
        restarts = 0
        peers = [(name, child) for name, child in processes if name != "native-worker"]
        while True:
            if plan.get("runtime") == "cpp" and worker_process is not None:
                _check_children(peers)
                index = next(
                    index
                    for index, (name, _) in enumerate(processes)
                    if name == "native-worker"
                )
                worker = processes[index][1]
                if worker.poll() is not None:
                    # Only a reaped child can release its owned lease. Close stale
                    # readiness before waiting or starting its replacement.
                    _retire_native_worker(plan, worker)
                    _stop(worker, plan.get("shutdown_timeout", 30))
                    require(
                        restarts < 3,
                        "Native worker restart budget exhausted; inspect logs/native-worker.log",
                    )
                    time.sleep(0.25 * 2**restarts)
                    _check_children(peers)
                    replacement = start(worker_process, worker_stream)
                    processes[index] = ("native-worker", replacement)
                    restarts += 1
                    _wait_native_worker(plan, replacement, peers)
                    _wait_ready(plan, processes)
                    print(
                        f"Native worker recovered ({restarts}/3); service ready: {plan['url']}",
                        file=sys.stderr,
                        flush=True,
                    )
            else:
                _check_children(processes)
            time.sleep(0.25)
    except KeyboardInterrupt:
        return {"status": "stopped", "workspace": plan["output"]}
    finally:
        with _cleanup_signals():
            for name, child in reversed(processes):
                try:
                    _stop(child, plan.get("shutdown_timeout", 30))
                except (OSError, subprocess.TimeoutExpired) as error:
                    print(
                        f"Could not finish cleanup for owned service process {name}: {error}",
                        file=sys.stderr,
                    )
            for stream in streams:
                stream.close()


def _wait_ready(plan, processes, *, worker_ready=None):
    deadline = time.monotonic() + plan.get("startup_timeout", 300)
    while time.monotonic() < deadline:
        _check_children(processes)
        if _http_ready(plan):
            if worker_ready is None:
                return
            remaining = deadline - time.monotonic()
            if remaining > 0 and worker_ready(remaining):
                return
        time.sleep(0.1)
    raise ValueError(
        f"Service did not become ready; inspect {Path(plan['output']) / 'logs'}"
    )


def _http_ready(plan):
    try:
        with _local_urlopen(plan["url"] + "/readyz", timeout=1) as response:
            data = json.load(response)
        if plan["runtime"] == "cpp":
            native = data.get("native", {})
            return (
                data.get("ready") is True
                and native.get("ready") is True
                and native.get("bundle_digest") == plan["bundle_digest"]
                and native.get("deployment_id") == plan["deployment_id"]
            )
        return data.get("status") == "ready"
    except (OSError, HTTPError, URLError, ValueError):
        return False


def _wait_redis(plan, child):
    import redis

    client = redis.Redis.from_url(
        plan["environment"]["REDIS_URL"], socket_connect_timeout=0.5, socket_timeout=0.5
    )
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            require(child.poll() is None, "Owned Redis process exited during startup")
            try:
                if client.info("server").get("process_id") == child.pid:
                    return
            except redis.RedisError:
                pass
            time.sleep(0.1)
        raise ValueError("Owned Redis process did not become ready")
    finally:
        client.close()


def _retire_native_worker(plan, child):
    """Fence a dead owned process; retain its warming slot and request streams."""
    import redis

    require(child.poll() is not None, "Cannot retire a live native worker")
    client = redis.Redis.from_url(
        plan["environment"]["REDIS_URL"], socket_connect_timeout=0.5, socket_timeout=0.5
    )
    try:
        candidates = []
        slot = plan["environment"].get("NATIVE_WORKER_SLOT", "0")
        for field, raw in client.hgetall("gpu:registry").items():
            try:
                record = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if (
                isinstance(record, dict)
                and record.get("deployment_id") == plan["deployment_id"]
                and record.get("worker_slot") == slot
            ):
                candidates.append((field, raw, record))
        require(
            len(candidates) <= 1, "Native worker slot has ambiguous registry ownership"
        )
        for field, raw, record in candidates:
            owner = record.get("worker_instance_id")
            require(
                record.get("pid") == child.pid
                and record.get("bundle_digest") == plan["bundle_digest"]
                and isinstance(owner, str)
                and owner,
                "Native worker registry belongs to a different process or bundle",
            )
            encoded = field if isinstance(field, bytes) else field.encode()
            lease = "native:worker-lease:" + hashlib.sha256(encoded).hexdigest()
            record["status"] = "warming"
            record["model_cache"] = {
                "schema_version": 1,
                "scope": "process",
                "entries": [],
                "total_entries": 0,
                "warmup": {
                    "workflow_id": record.get("workflow_id"),
                    "status": "warming",
                    "reason": "restart_pending",
                },
            }
            accepted = client.eval(
                "local current=redis.call('HGET',KEYS[1],ARGV[1]); "
                "local owner=redis.call('GET',KEYS[2]); "
                "if current~=ARGV[2] or (owner and owner~=ARGV[3]) then return 0 end; "
                "redis.call('HSET',KEYS[1],ARGV[1],ARGV[4]); "
                "if owner==ARGV[3] then redis.call('DEL',KEYS[2]) end; return 1",
                2,
                "gpu:registry",
                lease,
                field,
                raw,
                owner,
                json.dumps(record),
            )
            require(accepted == 1, "Native worker ownership changed during retirement")
    finally:
        client.close()


def _wait_native_worker(plan, child, companions=()):
    import redis

    client = redis.Redis.from_url(
        plan["environment"]["REDIS_URL"], socket_connect_timeout=0.5, socket_timeout=0.5
    )
    try:
        deadline = time.monotonic() + plan.get("startup_timeout", 300)
        while time.monotonic() < deadline:
            _check_children(companions)
            status = child.poll()
            detail = f"return code {status}"
            if status is not None and status < 0:
                detail += f", signal {-status}"
            require(
                status is None,
                f"Native worker exited during startup ({detail}); inspect logs/native-worker.log",
            )
            try:
                records = client.hgetall("gpu:registry").values()
                for raw in records:
                    try:
                        record = json.loads(raw)
                    except (TypeError, ValueError):
                        continue
                    if (
                        isinstance(record, dict)
                        and record.get("status") == "available"
                        and record.get("deployment_id") == plan["deployment_id"]
                        and record.get("bundle_digest") == plan["bundle_digest"]
                        and record.get("pid") == child.pid
                    ):
                        return
            except redis.RedisError:
                pass
            time.sleep(0.1)
        raise ValueError(
            "Native worker did not register as available; inspect logs/native-worker.log"
        )
    finally:
        client.close()


def _wait_scheduler(plan, child, port):
    deadline = time.monotonic() + plan.get("startup_timeout", 300)
    while time.monotonic() < deadline:
        require(
            child.poll() is None,
            "Scheduler exited during startup; inspect logs/scheduler.log",
        )
        try:
            with _local_urlopen(
                f"http://127.0.0.1:{port}/metrics", timeout=1
            ) as response:
                metrics = response.read()
            if isinstance(metrics, bytes):
                metrics = metrics.decode("utf-8")
            discovered = re.search(
                r"^physicsnemo_serve_scheduler_discovered_workers\s+(\S+)\s*$",
                metrics,
                re.MULTILINE,
            )
            if discovered and float(discovered.group(1)) >= 1:
                return
        except (OSError, HTTPError, URLError, ValueError):
            pass
        time.sleep(0.1)
    raise ValueError(
        "Scheduler did not discover the native worker; inspect logs/scheduler.log"
    )


def serve(
    project,
    built,
    *,
    repository,
    output,
    port=8080,
    dev=False,
    skip_build=False,
    dry_run=False,
    env_names=(),
    in_image=False,
):
    require(
        not (dev and env_names),
        "--env is image-serving-only; --dev already inherits exported host variables",
    )
    plan = (
        plan_host(
            project,
            built,
            output,
            repository=repository,
            port=port,
            skip_build=skip_build,
            in_image=in_image,
        )
        if dev
        else plan_image(project, built, output, port=port, env_names=env_names)
    )
    write_json(Path(plan["output"]) / "launch.json", plan)
    if dry_run:
        return {"status": "planned", **plan}
    if plan["kind"] == "image":
        return _serve_image(plan)
    if not plan.get("in_image"):
        from .admission import verify_providers

        verify_providers(
            built,
            environment=_process_environment(plan["environment"]),
            output=Path(plan["output"]) / "checks/providers.json",
        )
    require(
        shutil.which("redis-server"),
        "Host serving requires redis-server; install it before pnms serve --dev",
    )
    if not skip_build:
        require(
            shutil.which("cargo"),
            "Host serving requires Cargo for the service binaries",
        )
        with (Path(plan["output"]) / "logs/build.log").open("w") as stream:
            build = subprocess.Popen(
                plan["build_argv"],
                cwd=repository,
                env=_process_environment(plan["build_environment"]),
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                returncode = build.wait()
            except KeyboardInterrupt:
                stop_local_compiler(build)
                raise
        require(
            returncode == 0,
            f"Service build failed; inspect {plan['output']}/logs/build.log",
        )
    require(
        all(os.access(path, os.X_OK) for path in plan["binaries"]),
        "Missing service binaries; rerun without --skip-build",
    )
    return _supervise(plan)


def _serve_image(plan):
    output = Path(plan["output"])
    container = None
    interrupted = False
    try:
        result = subprocess.run(
            plan["argv"], capture_output=True, text=True, check=False
        )
        (output / "logs/docker-run.log").write_text(result.stdout + result.stderr)
        cidfile = output / "container.id"
        if cidfile.is_file() and not cidfile.is_symlink():
            value = cidfile.read_text().strip()
            require(
                re.fullmatch(r"[a-f0-9]{64}", value), "Invalid owned container identity"
            )
            container = value
        require(
            result.returncode == 0 and container is not None,
            f"Docker service launch failed; inspect {output}/logs/docker-run.log",
        )
        child = _Container(
            container, python_gpu_executor=plan.get("python_gpu_executor")
        )
        processes = [("container", child)]
        if plan.get("runtime") == "python":
            _wait_ready(plan, processes, worker_ready=child.python_worker_ready)
        else:
            _wait_ready(plan, processes)
        print(
            f"Service ready: {plan['url']}\nWorkspace: {output}",
            file=sys.stderr,
            flush=True,
        )
        while True:
            _check_children([("container", child)])
            time.sleep(0.5)
    except KeyboardInterrupt:
        interrupted = True
        return {"status": "stopped", "workspace": str(output)}
    finally:
        with _cleanup_signals():
            if container is None:
                # Docker may have created the container before Ctrl-C interrupted run.
                cidfile = output / "container.id"
                if cidfile.is_file() and not cidfile.is_symlink():
                    value = cidfile.read_text().strip()
                    if re.fullmatch(r"[a-f0-9]{64}", value):
                        container = value
            if container is not None:
                try:
                    _clean_up_image(container, output, plan["shutdown_timeout"])
                except ValueError as error:
                    if interrupted:
                        raise
                    print(error, file=sys.stderr)


def _clean_up_image(container, output, timeout):
    def run(command, deadline):
        argv = ["docker", *command, container]
        try:
            result = subprocess.run(
                argv, capture_output=True, text=True, check=False, timeout=deadline
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return f"docker {command[0]}: {error}"
        if result.returncode:
            detail = result.stderr.strip() or result.stdout.strip()
            return f"docker {command[0]} exited {result.returncode}: {detail}"
        return None

    stop_error = run(["stop", "--time", str(timeout)], timeout + 10)
    with suppress(OSError, subprocess.TimeoutExpired):
        with (output / "logs/container.log").open("w") as stream:
            subprocess.run(
                ["docker", "logs", container],
                stdout=stream,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
                timeout=10,
            )
    remove_error = run(["rm", "--force"], 10)
    if remove_error:
        errors = [error for error in (stop_error, remove_error) if error]
        raise ValueError(
            f"Could not finish cleanup for owned container {container} in {output}: "
            + "; ".join(errors)
        )


class _Container:
    def __init__(self, identity, *, python_gpu_executor=None):
        self.identity = identity
        self.python_gpu_executor = python_gpu_executor

    def python_worker_ready(self, timeout):
        try:
            result = subprocess.run(
                [
                    "docker",
                    "exec",
                    self.identity,
                    "/bin/sh",
                    "-c",
                    'exec "${PHYSICSNEMO_SERVE_PYTHON_EXECUTABLE:-python3}" -c "$@"',
                    "pnms-worker-probe",
                    _PYTHON_WORKER_PROBE,
                    *([self.python_gpu_executor] if self.python_gpu_executor else []),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=min(timeout, 2),
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0

    def poll(self):
        result = subprocess.run(
            ["docker", "inspect", "--format", "{{json .State}}", self.identity],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if result.returncode:
            return 1
        state = json.loads(result.stdout)
        return None if state["Running"] else state["ExitCode"]
