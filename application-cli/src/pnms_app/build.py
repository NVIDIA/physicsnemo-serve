"""Immutable application build receipts and automatic stage handoff."""

from contextlib import contextmanager, nullcontext, suppress
import copy
import hashlib
import os
from pathlib import Path
import re
import uuid

from . import source as source_identity
from .common import (
    contained,
    file_identity,
    inventory,
    parse_json,
    read_json,
    require,
    snapshot,
    sorted_inventory,
    write_json,
)


def _read_selection(state, *, image):
    image_pointer = state / "last-image.json"
    pointer = (
        image_pointer
        if image and image_pointer.is_file()
        else state / "last-build.json"
    )
    if not pointer.is_file():
        return None
    selected = read_json(pointer)
    path = (
        Path(selected["build_receipt"])
        if pointer == image_pointer and "build_receipt" in selected
        else contained(state, selected["receipt"])
    )
    return path, selected, path.read_bytes()


def _read_selected_receipt(state, *, image):
    lock = state / "publication.lock"
    # Read older or absent state without creating files. A publisher creates
    # the lock before changing any selection and leaves the lock inode in place.
    if not lock.exists():
        try:
            receipt = _read_selection(state, image=image)
        except FileNotFoundError:
            if not lock.exists():
                raise
        else:
            if not lock.exists():
                return receipt
    with publication_lock({"root": state.parent}, shared=True):
        return _read_selection(state, image=image)


def read_build_receipt(state, *, image=False, pinned=None, missing_ok=False):
    """Read the selected receipt and verify the bytes used for artifact selection."""
    selected = {}
    if pinned is None:
        receipt = _read_selected_receipt(state, image=image)
        if receipt is None:
            require(missing_ok, "No successful application build; run pnms build first")
            return None
        path, selected, contents = receipt
    else:
        receipt, expected_sha256 = pinned
        state = state.resolve()
        path = contained(state, Path(receipt).relative_to(state))
        contents = path.read_bytes()
    sha256 = hashlib.sha256(contents).hexdigest()
    if pinned is None:
        matches = selected["identity"] == {
            "sha256": sha256,
            "size_bytes": len(contents),
        }
    else:
        matches = sha256 == expected_sha256
    require(matches, "successful build receipt changed")
    result = parse_json(contents.decode())
    require(isinstance(result, dict), "build receipt must be an object")
    if "image" in selected:
        result["image"] = selected["image"]
    return path, result, sha256


def last_build(project, *, image=False, pinned=None):
    path, result, sha256 = read_build_receipt(
        Path(project["root"]) / ".pnms", image=image, pinned=pinned
    )
    return verified_build(path, result, sha256, project=project)


def verified_build(path, result, sha256, *, project=None):
    require(result.get("status") == "complete", "build is incomplete; run pnms build")
    if project is not None:
        require(
            result.get("runtime") == project["runtime"]
            and result.get("name") == project["name"],
            "selected build belongs to a different application/runtime; run pnms build",
        )
    root = path.parent
    verify_build_artifact(root, result)
    return {**result, "root": str(root), "_receipt": (str(path), sha256)}


def verify_build_artifact(root, result):
    if result["runtime"] == "cpp":
        from .bundle import verify

        require(
            isinstance(result.get("bundle"), str)
            and isinstance(result.get("bundle_digest"), str)
            and re.fullmatch(r"[0-9a-f]{64}", result["bundle_digest"]),
            "build receipt is missing the sealed native bundle identity",
        )
        verify(contained(root, result["bundle"], exists=False), result["bundle_digest"])
    else:
        from .python import verify_plugin_snapshot

        plugin = result.get("python", {})
        require(
            isinstance(plugin, dict)
            and isinstance(plugin.get("plugin_root"), str)
            and isinstance(plugin.get("files"), list),
            "build receipt is missing the Python plugin snapshot identity",
        )
        verify_plugin_snapshot(
            contained(root, plugin["plugin_root"], exists=False), plugin["files"]
        )


def receipt_application(result):
    application = result.get("application", {})
    require(
        isinstance(application, dict)
        and application.get("name", result["name"]) == result["name"]
        and application.get("runtime", result["runtime"]) == result["runtime"]
        and all(
            isinstance(application.get(field, {}), dict) for field in ("build", "serve")
        ),
        "captured application settings differ from the build receipt",
    )
    return application


def _native_asset_source(reference, authored_root, input_root):
    path = authored_root / reference
    # Resolve the parent while preserving the leaf for the regular-file check.
    source = path.parent.resolve() / path.name
    if source.is_relative_to(authored_root):
        return input_root / source.relative_to(authored_root)
    # An absolute path can spell an in-tree directory differently on a
    # case-insensitive volume. Compare directory identity before keeping it live.
    for ancestor in source.parents:
        with suppress(FileNotFoundError, NotADirectoryError):
            if ancestor.samefile(authored_root):
                return input_root / source.relative_to(ancestor)
    return source


def build_application(
    project,
    *,
    repository,
    image=None,
    push=False,
    publish_result=True,
    refresh_lock=False,
):
    if (
        project["runtime"] == "cpp"
        and project.get("workflow", {}).get("template") == "transolver_surface"
    ):
        from .cfd import build_application as build_cfd

        return build_cfd(
            project,
            repository=repository,
            image=image,
            push=push,
            publish_result=publish_result,
            refresh_lock=refresh_lock,
        )
    if project["runtime"] == "cpp" and not project.get("_legacy_native"):
        from .config import validate_generated_native_executor_name

        validate_generated_native_executor_name(project["name"])
    if (
        project["runtime"] == "cpp"
        and project.get("build", {}).get("environment") == "container"
    ):
        from .container import build

        return build(
            project,
            repository=repository,
            image=image,
            push=push,
            publish_result=publish_result,
            refresh_lock=refresh_lock,
        )
    from . import bundle, environment_lock
    from .python import is_virtualenv_directory

    previous_lock = environment_lock.capture(project)
    build_id = uuid.uuid4().hex
    root = Path(project["root"]) / ".pnms/builds" / build_id
    root.mkdir(parents=True, exist_ok=False)
    sha = source_identity.revision(repository)
    result = {
        "schema_version": 1,
        "build_id": build_id,
        "status": "building",
        "runtime": project["runtime"],
        "name": project["name"],
        "source_sha": sha,
        "source_verification": source_identity.verify_producer(repository, sha),
        "application": copy.deepcopy(project.get("document", {})),
        "checks": {"model": "not_run", "application": "not_run", "http": "not_run"},
    }
    try:
        if project["runtime"] == "python":
            from .python import build_project

            authored_root = Path(project["root"]).resolve()
            descriptor = authored_root / "pnms.yaml"
            plugin_source = Path(project["plugin"])
            inputs = {}
            if plugin_source != authored_root and descriptor.is_file():
                inputs[descriptor.name] = file_identity(descriptor)
            if previous_lock is not None:
                inputs["pnms.lock"] = {
                    "sha256": hashlib.sha256(previous_lock).hexdigest(),
                    "size_bytes": len(previous_lock),
                }
            selected_python = environment_lock.python_identity(project)
            result["environment_lock"] = environment_lock.check(
                project, {}, refresh=refresh_lock, python=selected_python
            )
            built = build_project(project, root / "python", repository=repository)
            plugin_prefix = (
                plugin_source.relative_to(authored_root)
                if plugin_source.is_relative_to(authored_root)
                else Path(project.get("document", {}).get("plugin", plugin_source))
            )
            for entry in built.pop("inputs"):
                inputs.setdefault((plugin_prefix / entry["path"]).as_posix(), entry)
            result["inputs"] = sorted_inventory(
                [{**entry, "path": path} for path, entry in inputs.items()]
            )
            plugin = Path(built["plugin_root"])
            result["python"] = {
                **built,
                "plugin_root": plugin.relative_to(root).as_posix(),
                "files": inventory(
                    plugin,
                    include_directories=True,
                    include_execute_bits=os.name == "posix",
                ),
            }
            result["environment"] = built.get("environment", {})
            result["checks"]["application"] = "configuration_passed"
        else:
            from .model import build_models, is_model_builder_attempt
            from .native import build_workflow, bundle_operations, run_bundle

            authored_root = Path(project["root"]).resolve()
            input_root = root / "inputs"
            assets = {
                alias: _native_asset_source(reference, authored_root, input_root)
                for alias, reference in project.get("assets", {}).items()
            }
            source_dir = project.get("workflow", {}).get("source_dir")
            custom_source = Path(source_dir) if source_dir else None
            if custom_source is not None:
                custom_source = (authored_root / custom_source).resolve()
                # Keep project sources frozen and external sibling paths intact.
                if custom_source.is_relative_to(authored_root):
                    custom_source = input_root / custom_source.relative_to(
                        authored_root
                    )
            result["inputs"] = snapshot(
                authored_root,
                input_root,
                exclude_directory=lambda path: (
                    is_virtualenv_directory(path) or is_model_builder_attempt(path)
                ),
            )
            project = {
                **project,
                "root": input_root,
                "_state_root": authored_root,
                "assets": assets,
            }
            settings = project.get("build", {})

            def check_environment(environment):
                result["environment_lock"] = environment_lock.check(
                    project, environment, refresh=refresh_lock
                )

            models = build_models(
                project,
                root,
                repository=repository,
                source_sha=sha,
                cache_dir=authored_root / ".pnms/cache/models",
                environment_check=check_environment,
                environment_preflight=lambda environment: environment_lock.preflight(
                    project, environment, refresh=refresh_lock
                ),
                **{
                    key: settings[key]
                    for key in ("python", "runtime", "sdk_prefix", "gpu", "environment")
                    if key in settings
                },
            )
            result["environment"] = models["environment"]
            if "environment_lock" not in result:
                check_environment(models["environment"])
            result["models"] = {
                alias: {
                    **info,
                    "output_root": Path(info["output_root"])
                    .relative_to(root)
                    .as_posix(),
                    "package": Path(info["package"]).relative_to(root).as_posix(),
                }
                for alias, info in models["models"].items()
            }
            result["checks"]["model"] = "passed"
            write_json(root / "build.json", result)
            env = models["environment"]
            native_environment = env.get("native_environment", {})
            workflow = build_workflow(
                project,
                root / "workflow-build",
                repository=repository,
                sdk_prefix=Path(env["sdk_prefix"]),
                python=Path(env["python"]),
                backend=project["backend"],
                custom_source=custom_source,
                tensorrt_root=native_environment.get("TENSORRT_ROOT")
                or settings.get("tensorrt_root"),
                environment=native_environment,
            )
            result["workflow"] = {
                key: value
                for key, value in workflow.items()
                if key not in ("loader_environment",)
            }
            result["loader_environment"] = workflow.get("loader_environment", {})
            seal = bundle.assemble(
                project,
                models["models"],
                workflow,
                root / "bundle",
                repository=repository,
                environment=env,
                source_sha=sha,
            )
            result.update(bundle="bundle", bundle_digest=seal["bundle_digest"])
            default_operation, allowed_operations = bundle_operations(
                root / "bundle", project["name"]
            )
            cases = read_json(root / "bundle/fixtures/cases.json")["cases"]
            operations = []
            for case in cases:
                operation = case.get("operation", default_operation)
                require(
                    isinstance(operation, str) and operation in allowed_operations,
                    f"case {case['name']}: unknown operation {operation!r}",
                )
                operations.append(operation)
            if project.get("workflow", {}).get("template") == "custom":
                missing_operations = set(allowed_operations) - set(operations)
                require(
                    not missing_operations,
                    "qualification cases must cover every supported operation: "
                    + ", ".join(sorted(missing_operations)),
                )
            for index, (case, operation) in enumerate(
                zip(cases, operations, strict=True)
            ):
                request = root / "checks" / f"case-{index}.json"
                write_json(request, case["request"])
                executed = run_bundle(
                    root / "bundle",
                    request,
                    root / "checks" / f"case-{index}",
                    operation=operation,
                    repository=repository,
                    inputs={
                        alias: contained(root / "bundle", relative)
                        for alias, relative in case.get("inputs", {}).items()
                    },
                    input_metadata=case.get("files", {}),
                    environment={
                        **workflow.get("loader_environment", {}),
                        "CUDA_VISIBLE_DEVICES": env["gpu"].get("binding", "0"),
                    },
                )
                bundle.compare(
                    executed["result"]["payload"],
                    case["expected"],
                    rtol=case.get("rtol", 1e-5),
                    atol=case.get("atol", 1e-6),
                    where=f"fixture {case['name']}",
                )
                bundle.compare_artifacts(executed, case)
            result["checks"]["application"] = "passed"
        finish_build(
            project,
            root,
            result,
            repository=repository,
            image=image,
            push=push,
            publish_result=publish_result,
            previous_lock=previous_lock,
        )
        return {**result, "root": str(root)}
    except BaseException as error:
        result.update(status="failed", error=str(error))
        write_json(root / "build.json", result)
        raise


@contextmanager
def publication_lock(project, *, shared=False):
    """Guard publication and selection across processes; retain the lock inode."""
    state = Path(project.get("_state_root", project["root"])).resolve() / ".pnms"
    if not shared:
        state.mkdir(parents=True, exist_ok=True)
    with (state / "publication.lock").open("rb" if shared else "a+b") as handle:
        if os.name == "nt":
            import errno
            import msvcrt
            import time

            # CRT byte locks may extend beyond EOF. Readers and writers lock byte 0.
            handle.seek(0)
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno != errno.EACCES:
                        raise
                    # LK_LOCK gives up after ten attempts; publication must wait.
                    time.sleep(0.1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def finish_build(
    project, root, result, *, repository, image, push, publish_result, previous_lock
):
    from . import environment_lock
    from .images import staged_image

    gpu = project.get("build", {}).get("gpu")
    if (
        gpu is not None
        and result["runtime"] == "cpp"
        and result["environment"].get("kind") == "local"
        and not project.get("_container_image")
    ):
        # The authored descriptor stays unchanged when the CLI overrides its GPU.
        result["gpu_selector"] = gpu

    proof = result.get("source_verification")
    if proof and proof != source_identity.verify_producer(
        repository, result["source_sha"]
    ):
        result["source_verification"] = None
    if image:
        source_identity.require_verified_producer(result)
    prepared = (
        staged_image(
            project, result, root=root, repository=repository, image=image, push=push
        )
        if image
        else nullcontext()
    )
    with prepared as staged:
        completed = dict(result)
        promote = None
        if staged is not None:
            completed["image"] = staged.receipt
            promote = staged.promote
        if publish_result:
            state_project = {
                **project,
                "root": project.get("_state_root", project["root"]),
            }
            publish_success(
                state_project,
                root,
                completed,
                previous_lock=previous_lock,
                promote=promote,
            )
        else:
            lock = publication_lock(project) if promote is not None else nullcontext()
            with lock:
                if promote is not None:
                    environment_lock.require_unchanged(project, previous_lock)
                if result["runtime"] == "cpp":
                    verify_build_artifact(root, result)
                _complete(root, completed)
                if promote is not None:
                    promote()
    result.update(completed)


def _complete(root, result):
    result["status"] = "complete"
    write_json(
        root / "build.json",
        {key: value for key, value in result.items() if key != "root"},
    )


@contextmanager
def _restore_on_failure(paths):
    saved = {path: path.read_bytes() if path.exists() else None for path in paths}
    try:
        yield
    except BaseException:
        for path, contents in saved.items():
            if contents is None:
                path.unlink(missing_ok=True)
            else:
                temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
                temporary.write_bytes(contents)
                os.replace(temporary, path)
        raise


def publish_success(project, root, result, *, previous_lock, promote=None):
    """Publish the lock and success pointers together, restoring them on failure."""
    from . import environment_lock

    with publication_lock(project):
        # Qualification executes the workflow with access to the sealed assets.
        if result["runtime"] == "cpp":
            verify_build_artifact(root, result)
        state = Path(project["root"]) / ".pnms"
        paths = [
            Path(project["root"]) / "pnms.lock",
            state / "last-build.json",
            state / "last-image.json",
        ]
        with _restore_on_failure(paths):
            if "environment_lock" in result:
                environment_lock.commit(
                    project, result["environment_lock"], previous=previous_lock
                )
            _complete(root, result)
            publish(project, root)
            if "image" in result:
                publish_image(project, root / "build.json", result["image"])
            # Keep the local selection reversible until the tag update finishes.
            if promote is not None:
                promote()


def publish(project, root):
    state = Path(project["root"]) / ".pnms"
    write_json(
        state / "last-build.json",
        {
            "schema_version": 1,
            "receipt": (Path("builds") / root.name / "build.json").as_posix(),
            "identity": file_identity(root / "build.json"),
        },
    )


def publish_image(project, receipt, image, *, identity=None):
    state = (Path(project["root"]) / ".pnms").resolve()
    receipt = Path(receipt).resolve()
    reference = (
        {"receipt": receipt.relative_to(state).as_posix()}
        if receipt.is_relative_to(state)
        else {"build_receipt": str(receipt)}
    )
    write_json(
        state / "last-image.json",
        {
            "schema_version": 1,
            **reference,
            "identity": identity if identity is not None else file_identity(receipt),
            "image": image,
        },
    )


def package_build(
    path, *, project=None, working_directory=None, repository, image, push=False
):
    from .config import is_application_name, load_project
    from .images import staged_image

    path = Path(path).resolve()
    contents = path.read_bytes()
    identity = {
        "sha256": hashlib.sha256(contents).hexdigest(),
        "size_bytes": len(contents),
    }
    result = parse_json(contents.decode())
    require(
        isinstance(result, dict)
        and result.get("schema_version", 1) == 1
        and result.get("status") == "complete"
        and result.get("runtime") in ("cpp", "python")
        and is_application_name(
            result.get("name"), legacy_python=result["runtime"] == "python"
        )
        and isinstance(result.get("build_id"), str)
        and bool(result["build_id"]),
        "--from-build requires a completed application build receipt",
    )
    name, runtime = result["name"], result["runtime"]
    application = receipt_application(result)
    if project is None and working_directory is not None:
        project_root = Path(working_directory).resolve()
        builds = (project_root / ".pnms/builds").resolve()
        if path.parent.parent == builds and path.name == "build.json":
            require(
                path.parent.name == result["build_id"],
                "build receipt differs from its application build directory",
            )
            project = {"root": project_root}
    if project is not None:
        project_root = Path(project["root"])
        state = project_root / ".pnms"
        for pointer in (state / "last-build.json", state / "last-image.json"):
            if pointer.is_file():
                selected = read_json(pointer)
                require(isinstance(selected, dict), "build selection must be an object")
                reference = selected.get("build_receipt", selected.get("receipt"))
                if isinstance(reference, str) and (state / reference).resolve() == path:
                    require(
                        selected.get("identity") == identity,
                        "successful build receipt changed",
                    )
        if (
            not application
            and "name" not in project
            and any(
                (project_root / name).is_file() for name in ("pnms.yaml", "plugin.yaml")
            )
        ):
            # Older receipts can use the authored configuration of their project.
            project = load_project(project_root, repository, require_sources=False)
        if "name" in project:
            require(
                name == project["name"] and runtime == project["runtime"],
                "--from-build must name this application's completed build.json",
            )
    settings = {**(application or project or {}), "name": name, "runtime": runtime}
    with staged_image(
        settings,
        result,
        root=path.parent,
        repository=repository,
        image=image,
        push=push,
        receipt_packaging=True,
    ) as staged:
        packaged = staged.receipt
        # Packaging evidence is separate from the immutable original build receipt.
        report = path.parent / "images" / (uuid.uuid4().hex + ".json")
        paths = [report]
        if project is not None:
            paths.append(Path(project["root"]) / ".pnms/last-image.json")
        with publication_lock(project) if project is not None else nullcontext():
            with _restore_on_failure(paths):
                require(
                    file_identity(path) == identity, "successful build receipt changed"
                )
                write_json(report, {"build_id": result["build_id"], "image": packaged})
                if project is not None:
                    publish_image(project, path, packaged, identity=identity)
                require(
                    file_identity(path) == identity, "successful build receipt changed"
                )
                staged.promote()
    return {
        "schema_version": 1,
        "status": "complete",
        "build_id": result["build_id"],
        "image": packaged,
        "root": str(path.parent),
    }
