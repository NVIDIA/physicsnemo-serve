"""Optional Docker execution of the complete application build/run."""

import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile

from .common import read_json, require, write_json
from .gpu import launch_binding


def native_sdk_prefix(settings):
    return PurePosixPath(
        settings.get("container_sdk_prefix") or "/opt/physicsnemo-inference"
    )


def host_user_options():
    if not hasattr(os, "getuid") or not hasattr(os, "getgid"):
        return []
    uid = os.getuid()
    # Keep bind mounts writable and let compiler caches identify numeric users
    # even when the builder image has no passwd entry for the host UID.
    return ["--user", f"{uid}:{os.getgid()}", "--env", f"USER=pnms-{uid}"]


def run_owned(args, **options):
    """Capture an attached Docker run and remove its container on cancellation."""
    from .service import _cleanup_signals

    options.setdefault("text", True)
    options.setdefault("capture_output", True)
    with tempfile.TemporaryDirectory(prefix="pnms-docker-") as temporary:
        cidfile = Path(temporary) / "container.id"
        argv = [*args[:3], "--cidfile", str(cidfile), *args[3:]]
        try:
            return subprocess.run(argv, **options)
        except KeyboardInterrupt:
            with _cleanup_signals():
                try:
                    _remove_interrupted_container(
                        cidfile, cwd=options.get("cwd"), env=options.get("env")
                    )
                except (OSError, subprocess.TimeoutExpired) as error:
                    print(
                        f"pnms: Docker cancellation cleanup failed: {error}",
                        file=sys.stderr,
                    )
            raise


def _remove_interrupted_container(cidfile, *, cwd, env):
    # The Docker client writes its ID before asking the daemon to start the container.
    if not cidfile.is_file():
        return
    identity = cidfile.read_bytes().strip()
    if not re.fullmatch(rb"[a-f0-9]{64}", identity):
        return
    container = identity.decode("ascii")
    result = subprocess.run(
        ["docker", "rm", "--force", container],
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
    )
    if result.returncode and f"No such container: {container}" not in result.stderr:
        detail = (
            result.stderr.strip() or result.stdout.strip() or str(result.returncode)
        )
        print(f"pnms: Docker cleanup failed for {container}: {detail}", file=sys.stderr)


def result_document(stdout):
    """Read one final pnms document after a forwarding entrypoint's banner."""
    decoder = json.JSONDecoder()
    candidates, offset = [], 0
    for line in stdout.splitlines(keepends=True):
        stripped = line.lstrip(" \t")
        start = offset + len(line) - len(stripped)
        if stripped.startswith("{"):
            try:
                value, end = decoder.raw_decode(stdout, start)
            except ValueError:
                pass
            else:
                candidates.append((start, end, value))
        offset += len(line)
    # Pretty-printed nested objects are parts of their enclosing document,
    # rather than additional result documents.
    documents = [
        item
        for item in candidates
        if not any(other[0] < item[0] and item[1] <= other[1] for other in candidates)
    ]
    valid = len(documents) == 1 and not stdout[documents[0][1] :].strip()
    if not valid and stdout:
        print(stdout, file=sys.stderr, end="" if stdout.endswith("\n") else "\n")
    require(
        valid,
        "container did not return one unambiguous final pnms JSON result; "
        "build.builder_image must use an ENTRYPOINT that forwards the supplied command",
    )
    start, _, value = documents[0]
    if start:
        print(stdout[:start], file=sys.stderr, end="")
    return value


def _source_path(path, roots):
    resolved = path.resolve()
    authored = Path(os.path.abspath(path))
    require(
        not resolved.exists()
        or authored == resolved
        or any(authored.is_relative_to(root) for root in roots),
        f"container source path uses an external symlink: {path}; "
        f"select the resolved path instead: {resolved}",
    )
    return resolved


def _model_source_mounts(project, root, repository, mounts):
    """Expose the path-bearing inputs captured by model._capture in the image."""

    def bind(value, base):
        if not isinstance(value, str):
            return
        require(
            not value.startswith("~"),
            f"Container model inputs must use paths relative to the project or absolute: {value}",
        )
        path = _source_path(base / value, (root, repository))
        if path.exists() and not path.is_relative_to(root):
            mounts.setdefault(path if path.is_dir() else path.parent, True)

    authored = project.get("document", {}).get("models", {})
    for alias, selection in project.get("models", {}).items():
        path = Path(selection["project"]).resolve()
        bind(str(authored.get(alias, selection)["project"]), root)
        document = read_json(path)
        require(
            isinstance(document, dict), f"Model project must be a JSON object: {path}"
        )
        profile = selection.get("profile") or document.get("default_profile")
        effective = document | document.get("profiles", {}).get(profile, {})
        for key in ("adapter", "checkpoint", "config", "runtime", "toolchain_lock"):
            bind(effective.get(key), path.parent)
        for value in effective.get("source", []):
            bind(value, path.parent)
        for value in effective.get("assets", {}).values():
            bind(value, path.parent)
        if document.get("format_version") == 1 and document.get("recipe"):
            recipe_path = _source_path(
                path.parent / document["recipe"], (root, repository)
            )
            bind(str(recipe_path), path.parent)
            recipe = read_json(recipe_path)
            for item in [
                recipe.get("config"),
                recipe.get("checkpoint"),
                *recipe.get("assets", {}).values(),
            ]:
                if isinstance(item, dict):
                    bind(item.get("path"), recipe_path.parent)


def command(project, **options):
    args, _ = _command(project, **options)
    return args


def _command(
    project,
    *,
    repository,
    arguments,
    environment=None,
    source_sha=None,
    extra_mounts=None,
    recorded_docker_device=None,
):
    environment = dict(os.environ) if environment is None else environment
    settings = project.get("build", {})
    image = settings.get("builder_image")
    require(
        isinstance(image, str) and re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", image),
        "container execution needs a pinned immutable build.builder_image",
    )
    gpu = launch_binding(
        project.get("gpu", settings.get("gpu")),
        environment,
        docker=True,
        recorded_docker_device=recorded_docker_device,
        auto_select_single_gpu=True,
    )
    root, repository = Path(project["root"]).resolve(), Path(repository).resolve()
    mounts = {repository: True, root: False}
    # Inference consumes the selected compiled receipt and must not depend on
    # original authoring projects, checkpoints or profile files still existing.
    if arguments and arguments[0] in ("build", "check"):
        source_dir = project.get("workflow", {}).get("source_dir")
        if source_dir:
            source = _source_path(root / source_dir, (root, repository))
            if not source.is_relative_to(root) and not source.is_relative_to(
                repository
            ):
                mounts[source] = True
        _model_source_mounts(project, root, repository, mounts)
        for relative in project.get("assets", {}).values():
            asset = root / relative
            require(
                asset.is_file() and not asset.is_symlink(),
                f"asset must be a regular file: {asset}",
            )
            source = _source_path(asset, (root, repository))
            if not source.is_relative_to(root) and not source.is_relative_to(
                repository
            ):
                mounts.setdefault(source, True)
    for path, readonly in (extra_mounts or {}).items():
        path = Path(path).resolve()
        # Writable application/output bindings must not be downgraded by a
        # duplicate read-only input binding.
        mounts[path] = mounts.get(path, True) and readonly
    args = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "device=" + str(gpu),
        "--env",
        "CUDA_VISIBLE_DEVICES=0",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
    ]
    args += host_user_options()
    if source_sha:
        args += ["--env", "PNMS_SOURCE_SHA=" + source_sha]
    for path, readonly in mounts.items():
        require("," not in str(path), "Docker bind paths must not contain commas")
        args += [
            "--mount",
            f"type=bind,src={path},dst={path}" + (",readonly" if readonly else ""),
        ]
    args += [
        "--workdir",
        str(root),
        image,
        "python3",
        str(repository / "pnms"),
        *map(str, arguments),
    ]
    return args, gpu


def build(
    project,
    *,
    repository,
    image=None,
    push=False,
    publish_result=True,
    refresh_lock=False,
):
    from . import environment_lock, source as source_identity
    from .build import finish_build

    previous_lock = environment_lock.capture(project)
    sha = source_identity.revision(repository)
    proof = source_identity.verify_producer(repository, sha)
    profile = project.get("_legacy_native", {}).get("profile", "release.yaml")
    project_path = Path(project["root"])
    if profile != "release.yaml":
        project_path /= profile
    args = [
        "build",
        str(project_path),
        "--environment",
        "local",
        "--gpu",
        "0",
        "--container-process",
        "--no-publish",
        "--repository",
        str(repository),
    ]
    runtime = project.get("build", {}).get("runtime")
    if runtime:
        args += ["--runtime", str(runtime)]
    if refresh_lock:
        args.append("--refresh-lock")
    docker_args, docker_device = _command(
        project, repository=repository, arguments=args, source_sha=sha
    )
    result = run_owned(docker_args)
    require(
        result.returncode == 0,
        f"container build failed: {result.stderr or result.stdout}",
    )
    built = result_document(result.stdout)
    require(
        built.get("status") == "complete"
        and isinstance(built.get("environment"), dict)
        and isinstance(built.get("root"), str),
        "container did not forward the pnms build command to a complete build result",
    )
    require(
        built.get("source_sha") == sha,
        "container build source revision differs from the requested source",
    )
    # Linked-worktree Git metadata may be outside the bind mount. The host
    # verifies the checkout mounted as the container's producer source.
    built["source_verification"] = proof
    # Docker indices belong to the daemon. Prefer the physical UUID observed
    # inside the build when Docker was launched with an unmasked device index.
    environment = built["environment"]
    if docker_device.isdecimal():
        docker_device = environment.get("gpu", {}).get("uuid") or docker_device
    environment.update(
        kind="container",
        builder_image=project["build"]["builder_image"],
        docker_device=docker_device,
    )
    root = Path(built["root"])
    try:
        finish_build(
            project,
            root,
            built,
            repository=repository,
            image=image,
            push=push,
            publish_result=publish_result,
            previous_lock=previous_lock,
        )
    except BaseException as error:
        built.update(status="failed", error=str(error))
        write_json(
            root / "build.json",
            {key: value for key, value in built.items() if key != "root"},
        )
        raise
    return built
