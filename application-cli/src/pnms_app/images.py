"""Docker release packaging consumes built models and Python plugin snapshots."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import uuid

from .common import (
    digest,
    inventory_seals_directories,
    inventory_seals_execute_bits,
    require,
    sorted_inventory,
    write_json,
)
from .compatibility import PROBE as STACK_PROBE
from .source import (
    GIT_LINE_ENDING_GUIDANCE,
    export_inventory,
    require_verified_producer,
)

IMAGE_MANIFEST_TYPES = (
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
)

# This verifier deliberately uses only the image's Python standard library. It
# verifies the sealed files without launching models, services, Redis or CUDA.
CONTENT_PROBE = r"""
# PNMS_IMAGE_CONTENT_CHECK_V1
import hashlib, importlib.util, json, os, pathlib, subprocess, sys
def require(value, message):
    if not value:
        raise RuntimeError(message)
root = pathlib.Path(sys.argv[1]).resolve()
expected_digest, expected_source = sys.argv[2:4]
seal = json.loads((root / "inventory.json").read_text())
canonical = json.dumps(seal["files"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
require(seal["schema_version"] == 1, "unsupported inventory schema")
require(hashlib.sha256(canonical).hexdigest() == seal["bundle_digest"] == expected_digest, "bundle content identity differs")
include_execute_bits = any("execute_bits" in item for item in seal["files"])
files = []
for path in sorted(root.rglob("*"), key=lambda path: path.parts):
    relative = path.relative_to(root).as_posix()
    if relative == "inventory.json":
        continue
    if path.is_symlink():
        require(path.resolve().is_relative_to(root) and path.resolve().is_file(), "unsafe bundle symlink")
        files.append(dict(path=relative, symlink=os.readlink(path)))
    elif path.is_file():
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        status = path.stat()
        record = dict(path=relative, sha256=digest.hexdigest(), size_bytes=status.st_size)
        if include_execute_bits:
            record["execute_bits"] = f"{status.st_mode & 0o111:03o}"
        files.append(record)
    else:
        require(path.is_dir(), "unsupported bundle file type")
require(files == sorted(seal["files"], key=lambda item: item["path"].split("/")),
        "image bundle content differs from inventory")
descriptor = json.loads((root / "bundle.json").read_text())
require(descriptor["source_sha"] == expected_source, "image source identity differs")
require(descriptor["runtime"] == "cpp", "image omitted native application contract")
runner = root / descriptor["workflow"]["runner"]
require(runner.resolve().is_relative_to(root) and runner.is_file(), "native runner is not in the bundle")
environment = os.environ.copy()
torch = importlib.util.find_spec("torch")
if torch is not None and torch.origin:
    environment["LD_LIBRARY_PATH"] = os.pathsep.join([
        str(pathlib.Path(torch.origin).parent / "lib"), str(root / "workflow/lib"),
        environment.get("LD_LIBRARY_PATH", "")])
loaded = subprocess.run([str(runner), "--help"], env=environment, capture_output=True, text=True)
require(loaded.returncode == 0 and runner.name in loaded.stdout, "native loader check failed: " + loaded.stderr)
print(json.dumps(dict(status="passed", bundle_digest=seal["bundle_digest"],
                      source_sha=descriptor["source_sha"], native_load="passed", files=len(files))))
"""


PYTHON_BASE_PROBE = r"""
# PNMS_PYTHON_BASE_V1
import importlib.util, json, os, pathlib, sys
programs = ["/app/bin/inference-server", "/app/bin/worker-runtime", "/usr/bin/dumb-init", "/app/scripts/entrypoint.sh"]
scripts = ["plugin_dev.py", "plugin_runtime.py", "runtime_env_launcher.py", "inference_worker.py", "plugin_hook_runner.py"]
missing = [path for path in programs if not pathlib.Path(path).is_file() or not os.access(path, os.X_OK)]
missing += ["/app/scripts/" + name for name in scripts if not pathlib.Path("/app/scripts", name).is_file()]
missing += ["python:" + name for name in ("yaml", "jsonschema", "redis", "scicomp_rq") if importlib.util.find_spec(name) is None]
config = pathlib.Path(os.environ.get("WORKER_RUNTIME_CONFIG", "/app/scripts/worker_runtime_config.json"))
if not config.is_file():
    missing.append("worker runtime configuration")
elif not isinstance(json.loads(config.read_text()).get("python_runtime_envs"), dict):
    missing.append("python_runtime_envs")
worker_protocol = None
if not missing:
    sys.path.insert(0, "/app/scripts")
    import inference_worker
    worker_protocol = getattr(inference_worker, "PNMS_WORKER_PROTOCOL_VERSION", None)
print(json.dumps(dict(status="failed" if missing else "passed", capability="python-server-v1",
                      missing=missing, worker_protocol=worker_protocol)))
"""

PYTHON_CONTENT_PROBE = r"""
# PNMS_PYTHON_CONTENT_V1
import hashlib, json, pathlib, sys
sys.path.insert(0, "/app/scripts")
from plugin_runtime import load_plugin_manifest
def require(value, message):
    if not value:
        raise RuntimeError(message)
root = pathlib.Path("/opt/pnms/plugin")
authored_manifest = root.with_name("authored-plugin.yaml")
*options, expected_digest = sys.argv[1:]
require(set(options) <= {"--directories", "--execute-bits"}, "unsupported plugin inventory options")
require(root.is_dir() and not root.is_symlink(), "Python plugin image root must be a directory")
require(not authored_manifest.is_symlink() and (not authored_manifest.exists() or authored_manifest.is_file()),
        "Python plugin image has an invalid authored manifest")
directories = "--directories" in options
inventory = [{"path": ".", "directory": True}] if directories else []
file_count = 0
for path in sorted(root.rglob("*"), key=lambda path: path.parts):
    relative = path.relative_to(root).as_posix()
    require(not path.is_symlink(), "Python plugin image contains a symlink")
    if path.is_file():
        sealed = authored_manifest if relative == "plugin.yaml" and authored_manifest.is_file() else path
        digest = hashlib.sha256()
        with sealed.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        status = sealed.stat()
        record = dict(path=relative, sha256=digest.hexdigest(), size_bytes=status.st_size)
        if "--execute-bits" in options:
            record["execute_bits"] = f"{status.st_mode & 0o111:03o}"
        inventory.append(record)
        file_count += 1
    else:
        require(path.is_dir(), "Python plugin image contains an unexpected path")
        if directories:
            inventory.append({"path": relative, "directory": True})
actual = hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
require(actual == expected_digest, "Python plugin image inventory differs from build")
manifest = load_plugin_manifest(root / "plugin.yaml")
launcher = json.loads(pathlib.Path("/opt/pnms/python-launch.json").read_text())
config = json.loads(pathlib.Path("/opt/pnms/worker_runtime_config.json").read_text())
require(config == launcher["runtime_config"], "Python image launch configuration differs")
if authored_manifest.is_file():
    sys.path.insert(0, str(root.with_name("pnms_release_support")))
    from pipeline_runtime_config import direct_execute_stages
    authored = load_plugin_manifest(authored_manifest)
    original_stages = authored["pipeline"]["stages"]
    direct_stages = direct_execute_stages(original_stages)
    authored["pipeline"]["stages"] = direct_stages
    require(direct_stages != original_stages and manifest == authored and "scheduler" not in config["roles"],
            "Python runtime manifest differs from the authored direct execution route")
require(launcher["workflow_id"] == manifest["metadata"]["id"], "Python image workflow identity differs")
collection = root.with_name("plugins")
alias = collection / launcher["workflow_id"]
require(launcher["environment"]["PLUGIN_DIR"] == str(collection), "Python image plugin collection differs")
require(not collection.is_symlink() and list(collection.iterdir()) == [alias] and alias.is_symlink()
        and alias.readlink() == pathlib.Path("../plugin"), "Python image plugin is not isolated")
require(launcher["environment"]["PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID"] == manifest["metadata"]["id"], "Python enabled workflow differs")
for field in ("executor_class", "prepare_executor_class", "postprocess_executor_class", "readiness_executor_class"):
    executor = manifest["runtime"].get(field)
    if executor:
        require(executor in config["python_runtime_envs"], "declared Python executor has no runtime environment: " + executor)
launches = {
    name: value.get("launch") or {}
    for name, value in config["python_runtime_envs"].items()
}
executor = manifest["runtime"]["executor_class"]
launch = launches[executor]
require(launch.get("enabled"), "Python execution worker is not enabled")
kind = launch.get("device_kind")
require(kind in ("cpu", "gpu"), "Python execution worker has an invalid device kind")
gpu_executor_classes = sorted(
    name for name, launch in launches.items()
    if launch.get("enabled") and str(launch.get("device_kind")).strip().lower() == "gpu"
)
print(json.dumps(dict(status="passed", plugin_digest=actual, workflow_id=manifest["metadata"]["id"],
                      device_kind=kind, gpu_executor_classes=gpu_executor_classes, files=file_count)))
"""


def _python_probe(reference, probe, arguments=(), *, runner, log):
    return json.loads(
        _run(
            [
                "docker",
                "run",
                "--rm",
                "--platform",
                "linux/amd64",
                "--env",
                "NVIDIA_VISIBLE_DEVICES=void",
                "--env",
                "CUDA_VISIBLE_DEVICES=-1",
                "--entrypoint",
                "/bin/sh",
                reference,
                "-c",
                'pnms_probe=$1; shift; exec "${PHYSICSNEMO_SERVE_PYTHON_EXECUTABLE:-python3}" -c "$pnms_probe" "$@"',
                "pnms-python-probe",
                probe,
                *arguments,
            ],
            runner=runner,
            log=log,
        )
    )


def _run(command, *, runner, log, timeout=None, text=True):
    command = [str(part) for part in command]
    try:
        result = runner(
            command,
            capture_output=True,
            text=text,
            check=False,
            **({"timeout": timeout} if timeout is not None else {}),
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        with log.open("a") as stream:
            stream.write(json.dumps({"command": command, "error": str(error)}) + "\n")
        raise ValueError(
            f"Docker operation could not finish: {error}; diagnostics: {log}"
        ) from error
    with log.open("a") as stream:
        stream.write(
            json.dumps(
                {
                    "command": [str(part) for part in command],
                    "returncode": result.returncode,
                }
            )
            + "\n"
        )
        for output in (result.stdout, result.stderr):
            if isinstance(output, bytes):
                output = output.decode("utf-8", errors="replace")
            if output:
                stream.write(output if output.endswith("\n") else output + "\n")
    require(result.returncode == 0, f"Docker operation failed; diagnostics: {log}")
    return result.stdout


def _inspect(reference, *, runner, log):
    value = json.loads(
        _run(["docker", "image", "inspect", reference], runner=runner, log=log)
    )
    require(
        isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict),
        "Docker image configuration inspection is invalid",
    )
    require(
        re.fullmatch(r"sha256:[0-9a-f]{64}", value[0].get("Id", "")),
        "Docker image identity is invalid",
    )
    return value[0]


def _config_from_build_history(manifest_id, metadata_path, *, runner, log):
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    ref = metadata.get("buildx.build.ref") if isinstance(metadata, dict) else None
    parts = ref.split("/") if isinstance(ref, str) else []
    require(
        len(parts) == 3 and all(parts),
        "Docker did not provide a build record for the image configuration digest",
    )
    builder, _, record = parts
    raw = _run(
        [
            "docker",
            "buildx",
            "--builder",
            builder,
            "history",
            "inspect",
            "attachment",
            record,
            manifest_id,
        ],
        runner=runner,
        log=log,
        text=False,
    )
    require(
        "sha256:" + hashlib.sha256(raw).hexdigest() == manifest_id,
        "Buildx manifest digest does not match the loaded image",
    )
    manifest = json.loads(raw)
    config = manifest.get("config") if isinstance(manifest, dict) else None
    return config.get("digest") if isinstance(config, dict) else None


def _identity(inspected, metadata_path, *, runner, log):
    """Keep Docker's runnable ID distinct from the OCI configuration digest."""
    image_id = inspected["Id"]
    descriptor = inspected.get("Descriptor")
    config_digest, kind = image_id, "image-config"
    if descriptor is not None:
        # The containerd store exposes the manifest digest as Id. Read its
        # configuration from the annotation or the matching raw build manifest.
        require(
            isinstance(descriptor, dict)
            and descriptor.get("digest") == image_id
            and descriptor.get("mediaType") in IMAGE_MANIFEST_TYPES,
            "loaded release must have a single-platform image manifest identity",
        )
        annotations = descriptor.get("annotations", {})
        config_digest = (
            annotations.get("config.digest") if isinstance(annotations, dict) else None
        )
        if config_digest is None:
            config_digest = _config_from_build_history(
                image_id, metadata_path, runner=runner, log=log
            )
        kind = "oci-manifest"
    require(
        isinstance(config_digest, str)
        and re.fullmatch(r"sha256:[0-9a-f]{64}", config_digest),
        "Docker did not expose a valid built image configuration digest",
    )
    return {
        "image_config_digest": config_digest,
        "runtime_identity": {"kind": "image-config", "value": config_digest},
        "docker_identity": {"kind": kind, "value": image_id},
    }


def _run_native_command(
    reference, script, arguments=(), *, docker_options=(), runner, log, timeout
):
    name = "pnms-native-probe-" + uuid.uuid4().hex
    try:
        return _run(
            [
                "docker",
                "run",
                "--rm",
                "--name",
                name,
                "--platform",
                "linux/amd64",
                "--env",
                "NVIDIA_VISIBLE_DEVICES=void",
                "--env",
                "CUDA_VISIBLE_DEVICES=-1",
                *docker_options,
                reference,
                "python3",
                "-c",
                script,
                *arguments,
            ],
            runner=runner,
            log=log,
            timeout=timeout,
        )
    except BaseException:
        # A base that ignores CMD may start its own long-lived server. Stop
        # only this named probe if the Docker client times out or is interrupted.
        try:
            runner(
                ["docker", "rm", "--force", name],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
        except Exception:
            pass
        raise


def _base_startup(reference, *, runner, log):
    """Require base initialization to forward the native service command."""
    inspected = _inspect(reference, runner=runner, log=log)
    entrypoint = inspected.get("Config", {}).get("Entrypoint") or []
    require(
        isinstance(entrypoint, list)
        and all(isinstance(part, str) and part for part in entrypoint),
        "runtime base entrypoint is invalid",
    )
    marker = "PNMS_BASE_COMMAND_FORWARD_V1"
    output = _run_native_command(
        reference, f"print({marker!r})", runner=runner, log=log, timeout=30
    )
    require(
        output.splitlines().count(marker) == 1,
        "runtime base initialization does not forward the supplied command",
    )
    return {
        "entrypoint": entrypoint,
        "command": ["python3", "-m", "pnms_app.image_entrypoint"],
    }


def _native_probe(
    reference, script, arguments, *, result_keys, docker_options=(), runner, log
):
    output = _run_native_command(
        reference,
        script,
        arguments,
        docker_options=docker_options,
        runner=runner,
        log=log,
        timeout=900,
    )
    # The inherited entrypoint can write its own messages around the probe output.
    records = []
    for line in output.splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.keys() >= result_keys:
            records.append(record)
    require(
        len(records) == 1,
        "runtime base initialization must forward the supplied native probe command; "
        f"expected one probe record; diagnostics: {log}",
    )
    return records[0]


def _stack(
    reference,
    expected,
    *,
    bundle=None,
    library="libphysicsnemo_workflow.so",
    runner,
    log,
):
    mounted = (
        [
            "--mount",
            f"type=bind,src={Path(bundle).resolve()},dst=/opt/physicsnemo-release,readonly",
        ]
        if bundle
        else []
    )
    observed = _native_probe(
        reference,
        STACK_PROBE,
        ["/opt/physicsnemo-release/workflow/lib/" + library],
        result_keys={"schema_version", "workflow_binary"},
        docker_options=mounted,
        runner=runner,
        log=log,
    )
    for key in (
        "system",
        "machine",
        "libc",
        "torch",
        "cuda",
        "cxx11_abi",
        "tensorrt",
        "torch_libraries",
        "system_libraries",
        "driver_libraries",
        "workflow_binary",
    ):
        if expected.get(key) != observed.get(key):
            details = ""
            if isinstance(expected.get(key), dict) and isinstance(
                observed.get(key), dict
            ):
                differences = sorted(
                    name
                    for name in set(expected[key]) | set(observed[key])
                    if expected[key].get(name) != observed[key].get(name)
                )
                details = " (" + ", ".join(differences[:5]) + ")"
            require(
                False,
                f"runtime image stack is incompatible at {key}{details}; "
                f"select a matching image or explicitly rebuild in it; diagnostics: {log}",
            )
    return observed


def _registry_manifest(reference, *, runner, log):
    return _run(
        ["docker", "buildx", "imagetools", "inspect", "--raw", reference],
        runner=runner,
        log=log,
        text=False,
    )


def _upload(staging, config_digest, *, runner, log):
    _run(["docker", "push", staging], runner=runner, log=log)
    raw = _registry_manifest(staging, runner=runner, log=log)
    manifest = json.loads(raw)
    require(
        isinstance(manifest, dict)
        and manifest.get("schemaVersion") == 2
        and "manifests" not in manifest
        and manifest.get("mediaType", IMAGE_MANIFEST_TYPES[0]) in IMAGE_MANIFEST_TYPES,
        "published registry manifest must be a single-platform image",
    )
    config = manifest.get("config")
    require(
        isinstance(config, dict) and config.get("digest") == config_digest,
        "published registry manifest configuration identity differs from built image",
    )
    return raw


def _promote(image, reference, raw, *, runner, log):
    _run(
        [
            "docker",
            "buildx",
            "imagetools",
            "create",
            "--prefer-index=false",
            "--tag",
            image,
            reference,
        ],
        runner=runner,
        log=log,
    )
    require(
        _registry_manifest(image, runner=runner, log=log) == raw,
        "registry tag differs from the verified manifest after promotion",
    )


def source_context(repository, source_sha, output, *, native, metadata=None):
    """Freeze committed packaging inputs, or inputs bound to an exported receipt.

    Exported QA sources carry source.json and source-inventory.json together;
    PNMS_SOURCE_METADATA explicitly selects that source.json for CLI packaging.
    """
    repository, output = Path(repository).resolve(), Path(output)
    python_dockerfile = "application-cli/docker/Dockerfile.python"
    python_inputs = (
        python_dockerfile,
        "application-cli/src/pnms_app/python_release.py",
    )
    runtime_config_helper = "scripts/pipeline_runtime_config.py"
    inputs = (
        (
            "Cargo.toml",
            "Cargo.lock",
            ".cargo",
            "crates",
            "application-cli",
            "scripts",
            "python",
        )
        if native
        else (*python_inputs, runtime_config_helper)
    )
    guidance = (
        "For --from-build, use the exact clean source revision from the build receipt; "
        "for exported sources set PNMS_SOURCE_METADATA to the verified source.json "
        "beside source-inventory.json."
    )
    require(
        isinstance(source_sha, str) and re.fullmatch(r"[0-9a-f]{40}", source_sha),
        "image source revision is missing or invalid. " + guidance,
    )

    def git(*arguments, input_data=None):
        try:
            return subprocess.check_output(
                ["git", "--no-replace-objects", "-C", str(repository), *arguments],
                input=input_data,
                stderr=subprocess.PIPE,
            )
        except (OSError, subprocess.CalledProcessError) as error:
            raise ValueError(
                "image source Git verification failed. " + guidance
            ) from error

    committed = (repository / ".git").exists()
    if committed:
        checkout_sha = git("rev-parse", "HEAD").decode().strip()
        require(
            checkout_sha == source_sha,
            f"image source revision differs from the build receipt: checkout {checkout_sha}, "
            f"build {source_sha}. " + guidance,
        )
        # Git export attributes can omit or rewrite archived files. Read tree
        # entries and raw blobs before comparing them with the worktree.
        listing = git("ls-tree", "--full-tree", "-r", "-z", source_sha, "--", *inputs)
        files = []
        for entry in listing.split(b"\0")[:-1]:
            fields, path = entry.split(b"\t", 1)
            mode, kind, oid = fields.split()
            name = os.fsdecode(path)
            require(
                kind == b"blob" and mode in (b"100644", b"100755"),
                f"image source is not a regular file: {name}. " + guidance,
            )
            files.append((name, int(mode, 8) & 0o777, oid))
        objects = git(
            "cat-file",
            "--batch",
            input_data=b"".join(oid + b"\n" for _, _, oid in files),
        )
        records = {}
        with io.BytesIO(objects) as stream:
            for name, mode, oid in files:
                header = stream.readline().split()
                require(
                    len(header) == 3 and header[:2] == [oid, b"blob"],
                    f"image source blob is missing: {name}. " + guidance,
                )
                size = int(header[2])
                data = stream.read(size)
                require(
                    len(data) == size and stream.read(1) == b"\n",
                    f"image source blob is incomplete: {name}. " + guidance,
                )
                records[name] = {
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "size_bytes": size,
                    "mode": mode,
                    "symlink": None,
                }
        provenance = {"kind": "git", "source_sha": source_sha}
    else:
        records, provenance = export_inventory(metadata, source_sha, guidance=guidance)
        records = {
            name: record
            for name, record in records.items()
            if any(name == item or name.startswith(item + "/") for item in inputs)
        }
    required = (
        {"Cargo.toml", "Cargo.lock", "application-cli/docker/Dockerfile.native"}
        if native
        else set(python_inputs)
    )
    require(
        required <= records.keys(),
        "image source inventory omits required packaging inputs",
    )
    output.mkdir(parents=True, exist_ok=False)
    for relative, record in records.items():
        path = Path(relative)
        require(
            not path.is_absolute()
            and ".." not in path.parts
            and path.as_posix() == relative
            and "\\" not in relative,
            "unsafe image source inventory path",
        )
        origin = repository / path
        require(
            record.get("symlink") is None
            and not any(
                parent.is_symlink()
                for parent in (origin, *origin.parents)
                if parent != repository and parent.is_relative_to(repository)
            )
            and origin.is_file(),
            "image source changed or contains a symlink: " + relative + ". " + guidance,
        )
        data = origin.read_bytes()
        mode = origin.stat().st_mode & 0o777
        require(
            len(data) == record["size_bytes"]
            and hashlib.sha256(data).hexdigest() == record["sha256"]
            and (
                os.name == "nt"
                or (
                    bool(mode & 0o111) == bool(record["mode"] & 0o111)
                    if committed
                    else mode == record["mode"]
                )
            ),
            "image source changed from its verified revision: "
            + relative
            + ". "
            + guidance
            + (f" {GIT_LINE_ENDING_GUIDANCE}" if committed else ""),
        )
        if (
            not native
            and relative == python_dockerfile
            and runtime_config_helper.encode() in data
        ):
            require(
                runtime_config_helper in records,
                "image source inventory omits required packaging inputs",
            )
        target = output / path
        target.parent.mkdir(parents=True, exist_ok=True)
        # Copy the bytes just verified, rather than reopening the live source.
        target.write_bytes(data)
        target.chmod(record["mode"])
    if committed:
        checkout_sha = git("rev-parse", "HEAD").decode().strip()
        require(
            checkout_sha == source_sha,
            f"image source revision changed during capture: checkout {checkout_sha}, "
            f"build {source_sha}. " + guidance,
        )
    return {**provenance, "context_digest": digest(records), "files": len(records)}


@dataclass(frozen=True)
class _StagedImage:
    """Verified image metadata with deferred release tagging."""

    receipt: dict
    promote: Callable[[], None]


def build_image(project, built, *, root, repository, image, push=False, runner=None):
    with staged_image(
        project,
        built,
        root=root,
        repository=repository,
        image=image,
        push=push,
        runner=runner,
    ) as staged:
        staged.promote()
        return staged.receipt


@contextmanager
def staged_image(
    project,
    built,
    *,
    root,
    repository,
    image,
    push=False,
    runner=None,
    receipt_packaging=False,
):
    """Assemble and verify a uniquely tagged image for guarded promotion."""
    from .build import verify_build_artifact

    runner = runner or subprocess.run
    root, repository = Path(root), Path(repository)
    native = built["runtime"] == "cpp"
    if not native:
        verify_build_artifact(root, built)
    if receipt_packaging:
        require_verified_producer(built)
    base = project.get("serve", {}).get("image") or project.get("build", {}).get(
        "builder_image"
    )
    require(
        isinstance(base, str) and re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", base),
        (
            "The build receipt lacks a pinned runtime image; rebuild with serve.image set to an "
            "immutable matched runtime image (registry/repository@sha256:...)"
            if receipt_packaging
            else "Set serve.image to an immutable matched runtime image (registry/repository@sha256:...) before --image packaging"
        ),
    )
    require(
        isinstance(image, str)
        and image
        and "@" not in image
        and not image.startswith("-")
        and not any(ch.isspace() for ch in image),
        "invalid release image name",
    )
    attempt = root / "images" / uuid.uuid4().hex
    attempt.mkdir(parents=True, exist_ok=False)
    log = attempt / "docker.log"
    image_repository = (
        image.rsplit(":", 1)[0] if ":" in image.rsplit("/", 1)[-1] else image
    )
    staging = f"{image_repository}:pnms-stage-{attempt.name}"
    build_started = False
    result = {
        "status": "building",
        "local_tag": image,
        "bundle_digest": built.get("bundle_digest"),
        "runtime_image": base,
        "checks": {
            "stack": "not_run" if native else "not_required",
            "contents": "not_run",
            "native_load": "not_run" if native else "not_required",
            "gpu_startup": "not_run",
            "http": "not_run",
        },
        "diagnostics": str(log),
    }
    try:
        context = attempt / "source"
        result["packaging_source"] = source_context(
            repository,
            built.get("source_sha"),
            context,
            native=native,
            metadata=os.environ.get("PNMS_SOURCE_METADATA"),
        )
        producer = built.get("source_verification") or {}
        producer_inventory = producer.get("source_inventory_sha256")
        packaging_inventory = result["packaging_source"].get("source_inventory_sha256")
        if producer_inventory and packaging_inventory:
            require(
                producer_inventory == packaging_inventory,
                "image source inventory differs from the producer source inventory; "
                "use the original verified export or rebuild from the packaging source",
            )
        if native:
            verify_build_artifact(root, built)
            expected = built["environment"]["stack"]
            compatibility = built.get("workflow", {}).get("compatibility")
            require(
                isinstance(compatibility, dict)
                and compatibility.get("schema_version") == 1
                and compatibility.get("torch_libraries")
                and compatibility.get("system_libraries")
                and compatibility.get("workflow_binary"),
                "build receipt lacks native provider hashes; rebuild the workflow before image packaging",
            )
            for key in (
                "system",
                "machine",
                "libc",
                "torch",
                "cuda",
                "cxx11_abi",
                "tensorrt",
            ):
                require(
                    expected.get(key) == compatibility.get(key),
                    f"native provider fingerprint differs from compiled model stack at {key}",
                )
            expected = compatibility
            library = built.get("workflow", {}).get(
                "library_name", "libphysicsnemo_workflow.so"
            )
            require(
                library in ("libphysicsnemo_workflow.so", "libtransolver_workflow.so"),
                "unsupported release workflow library",
            )
            _stack(
                base,
                expected,
                bundle=root / built["bundle"],
                library=library,
                runner=runner,
                log=log,
            )
            startup = _base_startup(base, runner=runner, log=log)
        else:
            python_base = _python_probe(base, PYTHON_BASE_PROBE, runner=runner, log=log)
            require(
                python_base.get("status") == "passed"
                and python_base.get("capability") == "python-server-v1",
                f"Python release base must be a full existing server image with its entrypoint and runtime environments; missing={python_base.get('missing', [])}; diagnostics: {log}",
            )
            worker_protocol = python_base.get("worker_protocol")
            require(
                type(worker_protocol) is int and worker_protocol == 1,
                "Python release base has an incompatible inference worker. "
                "Use a pinned server image built from a revision that supports PNMS "
                f"worker protocol 1. Found {worker_protocol!r}. See diagnostics in {log}.",
            )
            result["checks"]["python_base"] = "passed"
        iid = attempt / "image-id.txt"
        metadata_path = attempt / "build-metadata.json"
        contexts = (
            ["--build-context", "application-bundle=" + str(root / built["bundle"])]
            if native
            else [
                "--build-context",
                "application-plugin=" + str(root / built["python"]["plugin_root"]),
            ]
        )
        dockerfile = (
            context
            / "application-cli/docker"
            / ("Dockerfile.native" if native else "Dockerfile.python")
        )
        command = [
            "docker",
            "buildx",
            "build",
            "--platform",
            "linux/amd64",
            "--provenance=false",
            "--file",
            str(dockerfile),
            "--build-arg",
            "RUNTIME_IMAGE=" + base,
            "--build-arg",
            "SOURCE_SHA=" + built["source_sha"],
            "--build-arg",
            "WORKFLOW_ID=" + project["name"],
            "--build-arg",
            "BUNDLE_DIGEST=" + built.get("bundle_digest", ""),
            "--tag",
            staging,
            "--iidfile",
            str(iid),
            "--metadata-file",
            str(metadata_path),
            "--load",
            *contexts,
            str(context),
        ]
        if native:
            command[-1:-1] = [
                "--build-arg",
                "PNMS_NATIVE_ADAPTER=" + built.get("adapter", "tensor"),
            ]
        build_started = True
        _run(command, runner=runner, log=log)
        build_iid = iid.read_text().strip()
        require(
            re.fullmatch(r"sha256:[0-9a-f]{64}", build_iid),
            "Docker did not produce a valid build image digest",
        )
        loaded = _inspect(staging, runner=runner, log=log)
        image_id = loaded["Id"]
        identity = _identity(loaded, metadata_path, runner=runner, log=log)
        require(
            build_iid in (image_id, identity["image_config_digest"]),
            "loaded release tag identity differs from build output",
        )
        result.update(image_id=image_id, **identity)
        if native:
            configuration = loaded.get("Config", {})
            require(
                (configuration.get("Entrypoint") or []) == startup["entrypoint"]
                and configuration.get("Cmd") == startup["command"],
                "native image entrypoint must preserve runtime base initialization and forward the service command",
            )
            result["checks"]["entrypoint"] = "passed"
            result["startup"] = startup
            # Recheck after apt/pip stages too: the final image must retain the
            # matched provider closure rather than silently upgrading it.
            result["runtime_stack"] = _stack(
                image_id, expected, library=library, runner=runner, log=log
            )
            result["checks"]["stack"] = "passed"
            contents = _native_probe(
                image_id,
                CONTENT_PROBE,
                [
                    "/opt/physicsnemo-release",
                    built["bundle_digest"],
                    built["source_sha"],
                ],
                result_keys={"bundle_digest", "native_load"},
                runner=runner,
                log=log,
            )
            require(
                contents.get("status") == "passed"
                and contents.get("bundle_digest") == built["bundle_digest"]
                and contents.get("source_sha") == built["source_sha"]
                and contents.get("native_load") == "passed"
                and type(contents.get("files")) is int
                and contents["files"] > 0,
                "built image content or native loader verification did not pass",
            )
            result["checks"].update(contents="passed", native_load="passed")
            result["contents"] = contents
        else:
            # Image content identity uses the same order as the Linux QA probe.
            files = sorted_inventory(built["python"]["files"])
            plugin_digest = digest(files)
            options = ["--execute-bits"] if inventory_seals_execute_bits(files) else []
            if inventory_seals_directories(files):
                options.append("--directories")
            contents = _python_probe(
                image_id,
                PYTHON_CONTENT_PROBE,
                [*options, plugin_digest],
                runner=runner,
                log=log,
            )
            require(
                contents.get("status") == "passed"
                and contents.get("plugin_digest") == plugin_digest
                and isinstance(contents.get("workflow_id"), str)
                and contents.get("device_kind") in ("cpu", "gpu")
                and isinstance(contents.get("gpu_executor_classes"), list)
                and all(
                    isinstance(name, str) and name
                    for name in contents["gpu_executor_classes"]
                )
                and type(contents.get("files")) is int
                and contents["files"] > 0,
                "Python image content or launch configuration verification did not pass",
            )
            result["checks"]["contents"] = "passed"
            result["contents"] = contents
        raw = (
            _upload(staging, result["image_config_digest"], runner=runner, log=log)
            if push
            else None
        )
        receipt = {**result, "status": "complete"}
        if raw is not None:
            reference = f"{image_repository}@sha256:{hashlib.sha256(raw).hexdigest()}"
            receipt["registry_digest"] = reference

        def promote():
            write_json(attempt / "image.json", receipt)
            if raw is not None:
                _promote(image, reference, raw, runner=runner, log=log)
                # Preserve a confirmed registry change in the failed attempt receipt
                # if local tagging subsequently fails.
                result["registry_digest"] = reference
            _run(["docker", "image", "tag", image_id, image], runner=runner, log=log)

        yield _StagedImage(receipt, promote)
    except BaseException as error:
        result.update(status="failed", error=str(error))
        write_json(attempt / "image.json", result)
        raise
    finally:
        if build_started:
            try:
                _run(
                    ["docker", "image", "rm", "--no-prune", staging],
                    runner=runner,
                    log=log,
                )
            except (OSError, ValueError):
                pass
