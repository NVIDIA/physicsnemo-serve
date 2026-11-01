"""Application commands; runtime tooling is imported only after dispatch."""

import argparse
import json
from pathlib import Path
import signal
import sys
import subprocess
import uuid

from .common import read_json, repository_root, require
from .config import load_project, plan


def parser():
    root = argparse.ArgumentParser(
        description="PhysicsNeMo Serve application development and release"
    )
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("init", "check", "build", "run", "serve"):
        cmd = commands.add_parser(name)
        cmd.add_argument(
            "project",
            nargs="?",
            type=Path,
            default=None if name == "build" else Path("."),
        )
        cmd.add_argument("--repository", type=Path)
        cmd.add_argument(
            "--json", action="store_true", help="Structured output (also the default)"
        )
        if name == "init":
            cmd.add_argument("--runtime", choices=("python", "cpp"), default="python")
            cmd.add_argument("--backend", choices=("aoti", "tensorrt"))
            cmd.add_argument("--template", choices=("tensor", "custom"))
            cmd.add_argument("--model-project", type=Path)
            cmd.add_argument("--pipeline", default="simple")
        if name in ("build", "check"):
            cmd.add_argument("--environment", choices=("local", "container"))
            # Preserve "./" so Python lookup can distinguish paths from commands.
            cmd.add_argument("--python")
            cmd.add_argument("--runtime", dest="native_runtime")
            cmd.add_argument("--sdk-prefix", type=Path)
            cmd.add_argument("--gpu")
        if name == "build":
            cmd.add_argument("--plan", action="store_true")
            cmd.add_argument("--image")
            cmd.add_argument("--push", action="store_true")
            cmd.add_argument("--from-build", type=Path)
            cmd.add_argument(
                "--refresh-lock",
                action="store_true",
                help="Accept the selected stack in pnms.lock after a successful build",
            )
            cmd.add_argument(
                "--container-process", action="store_true", help=argparse.SUPPRESS
            )
            cmd.add_argument(
                "--no-publish", action="store_true", help=argparse.SUPPRESS
            )
        if name == "check":
            cmd.add_argument("--config-only", action="store_true")
            cmd.add_argument("--through-phase")
        if name in ("run", "serve"):
            cmd.add_argument("--dev", action="store_true")
            cmd.add_argument("--output", type=Path)
            cmd.add_argument("--gpu")
            cmd.add_argument(
                "--host-process", action="store_true", help=argparse.SUPPRESS
            )
        if name == "run":
            cmd.add_argument("--input", required=True, type=Path)
            cmd.add_argument("--build-receipt", nargs=2, help=argparse.SUPPRESS)
            cmd.add_argument(
                "--input-file", action="append", default=[], metavar="ALIAS=PATH"
            )
            cmd.add_argument(
                "--input-file-media-type",
                action="append",
                default=[],
                metavar="ALIAS=TYPE",
                help="Set a supplied file's media type (repeatable, defaults to filename inference)",
            )
            cmd.add_argument("--through-phase")
            cmd.add_argument(
                "--content-type",
                choices=("application/json", "multipart/form-data"),
                help="Select the Python request content type (defaults to the manifest)",
            )
            cmd.add_argument(
                "--operation",
                help="Select a native operation (uses the bundle default when omitted)",
            )
        if name == "serve":
            cmd.add_argument("--port", type=int)
            cmd.add_argument("--skip-build", action="store_true")
            cmd.add_argument(
                "--env",
                action="append",
                default=[],
                metavar="NAME",
                help="Forward an exported host variable by name to the image (repeatable)",
            )
    return root


def _model_options(project):
    build = project.get("build", {})
    return {
        key: build[key]
        for key in ("python", "runtime", "sdk_prefix", "gpu", "environment")
        if key in build
    }


def execute(args):
    if args.command == "build":
        require(not args.push or args.image, "--push requires --image")
        if args.from_build:
            require(not args.plan, "--plan cannot be combined with --from-build")
            require(args.image, "--from-build requires --image")
            require(
                not args.refresh_lock,
                "--refresh-lock requires a new build; it cannot be combined with --from-build",
            )
    env_names = ()
    if args.command == "serve":
        from .service import image_environment_names

        names = getattr(args, "env", ())
        require(
            not (args.dev and names),
            "--env is image-serving-only; --dev already inherits exported host variables",
        )
        env_names = image_environment_names(names)
    repository = repository_root(args.repository)
    if args.command == "init":
        if args.runtime == "cpp":
            from .scaffold import init_native

            return init_native(
                args.project,
                repository=repository,
                backend=args.backend or "aoti",
                template=args.template or "tensor",
                model_project=args.model_project,
            )
        require(
            not (args.backend or args.template or args.model_project),
            "native options require --runtime cpp",
        )
        from .python import init_project

        return init_project(
            args.project,
            args.project.name,
            repository=repository,
            pipeline_profile=args.pipeline,
        )
    if args.command == "build" and args.from_build:
        from .build import package_build

        authored = (
            load_project(args.project, repository, require_sources=False)
            if args.project is not None
            else None
        )
        return package_build(
            args.from_build,
            project=authored,
            working_directory=Path.cwd(),
            repository=repository,
            image=args.image,
            push=args.push,
        )
    dev_serve = args.command == "serve" and args.dev
    frozen = args.command in ("run", "serve") and not args.dev
    pinned_build = getattr(args, "build_receipt", None)
    require(
        pinned_build is None or (args.host_process and not args.dev),
        "--build-receipt requires a container inference subprocess",
    )
    project = load_project(
        args.project or Path("."),
        repository,
        require_sources=not (frozen or dev_serve),
        require_python_sources=dev_serve,
        pinned_build=pinned_build,
        prefer_frozen=frozen,
        image=args.command == "serve" and frozen,
    )
    built = project.pop("_selected_build", None)
    if getattr(args, "container_process", False):
        from .container import native_sdk_prefix

        project["_container_image"] = project.get("build", {}).get("builder_image")
        settings = project.setdefault("build", {})
        for key in ("python", "runtime", "sdk_prefix", "venv"):
            settings.pop(key, None)
        settings["python"] = sys.executable
        sdk = native_sdk_prefix(settings)
        if Path(sdk).is_dir():
            settings["sdk_prefix"] = str(sdk)
    if project["runtime"] == "python":
        require(
            getattr(args, "environment", None) != "container",
            "Python source builds use the local environment; --environment container is native-only. Use --image for Python Docker release packaging",
        )
        unsupported = [
            key for key in ("native_runtime", "sdk_prefix") if getattr(args, key, None)
        ]
        if getattr(args, "gpu", None) is not None and (
            args.command != "serve" or args.dev
        ):
            unsupported.append("gpu")
        require(
            not unsupported,
            "python project cannot use native options: " + ", ".join(unsupported),
        )
        require(
            not getattr(args, "input_file", None),
            "Python multipart input is described in --input JSON; --input-file is native-only",
        )
        require(
            getattr(args, "operation", None) is None,
            "--operation is native-only",
        )
    else:
        require(
            getattr(args, "through_phase", None) is None,
            "--through-phase is Python-only. Remove it for native C++ projects.",
        )
        require(
            getattr(args, "content_type", None) is None,
            "--content-type is Python-only",
        )
    for arg, key in (
        ("environment", "environment"),
        ("python", "python"),
        ("native_runtime", "runtime"),
        ("sdk_prefix", "sdk_prefix"),
        ("gpu", "gpu"),
    ):
        value = getattr(args, arg, None)
        if value is not None:
            settings = (
                project
                if key == "gpu" and args.command in ("run", "serve")
                else project.setdefault("build", {})
            )
            settings[key] = str(value)
    if (
        args.command in ("build", "check")
        and project.get("build", {}).get("environment") == "container"
        and not getattr(args, "config_only", False)
    ):
        require(
            args.python is None and args.sdk_prefix is None,
            "Container execution takes Python and the SDK from build.builder_image. "
            "Use --environment local with --python or --sdk-prefix.",
        )
    if args.command == "build":
        if args.plan:
            return {
                **plan(project),
                "image": args.image,
                "publication": "requested" if args.push else "not_requested",
            }
        from .build import build_application

        return build_application(
            project,
            repository=repository,
            image=args.image,
            push=args.push,
            publish_result=not args.no_publish,
            refresh_lock=args.refresh_lock,
        )
    if args.command == "check":
        if project["runtime"] == "python":
            from .python import check_project

            return check_project(
                project,
                repository=repository,
                config_only=args.config_only,
                through_phase=args.through_phase,
            )
        if project.get("workflow", {}).get("template") == "transolver_surface":
            from .cfd import check_project

            return check_project(
                project,
                repository=repository,
                config_only=args.config_only,
                **_model_options(project),
            )
        from .model import check_models

        return check_models(
            project,
            project["root"] / ".pnms/checks" / uuid.uuid4().hex,
            repository=repository,
            config_only=args.config_only,
            **_model_options(project),
        )
    from .build import last_build, receipt_application

    if built is None and (not args.dev or project["runtime"] == "cpp"):
        built = last_build(project, image=args.command == "serve" and not args.dev)
    output = (
        args.output or project["root"] / ".pnms/runs" / uuid.uuid4().hex
    ).resolve()
    if built:
        artifact = (
            built["python"]["plugin_root"]
            if project["runtime"] == "python"
            else built["bundle"]
        )
        require(
            not output.is_relative_to((Path(built["root"]) / artifact).resolve()),
            f"{args.command} output directory must be outside the selected build artifact: {output}",
        )
    if args.command == "run":
        input_file_media_types = {}
        for item in args.input_file_media_type:
            alias, sep, media_type = item.partition("=")
            require(
                sep
                and alias
                and media_type.strip()
                and alias not in input_file_media_types,
                "--input-file-media-type requires unique ALIAS=TYPE",
            )
            input_file_media_types[alias] = media_type
        if project["runtime"] == "python":
            from .python import run_project

            effective = dict(project)
            authored_plugin = None
            expected_python_version = None
            if built:
                authored_plugin = project["root"] / receipt_application(built).get(
                    "plugin", "."
                )
                effective["plugin"] = (
                    Path(built["root"]) / built["python"]["plugin_root"]
                )
                environment = built["environment"]
                effective["python_executable"] = environment["python_executable"]
                expected_python_version = environment.get("python_version")
            return run_project(
                effective,
                args.input,
                output,
                repository=repository,
                dev=args.dev,
                through_phase=args.through_phase,
                content_type=args.content_type,
                input_file_media_types=input_file_media_types,
                authored_plugin=authored_plugin,
                expected_python_version=expected_python_version,
                snapshot_inventory=built["python"]["files"] if built else None,
            )
        require(
            not args.dev,
            "C++ source changes require pnms build; run uses the compiled bundle",
        )
        from .native import bundle_operations, run_bundle

        bundle = Path(built["root"]) / built["bundle"]
        operation = args.operation
        if operation is not None:
            descriptor = read_json(bundle / "bundle.json")
            if descriptor.get("adapter") == "transolver_surface":
                # The dedicated runner implements a single operation.
                allowed = ["run"]
            else:
                _, allowed = bundle_operations(bundle, descriptor.get("name"))
            require(
                operation in allowed,
                f"unknown native operation {operation!r}. Supported operations: "
                + ", ".join(allowed),
            )
        inputs = {}
        for item in args.input_file:
            alias, sep, path = item.partition("=")
            require(
                sep and alias and alias not in inputs,
                "--input-file requires unique ALIAS=PATH",
            )
            input_path = Path(path)
            require(
                not input_path.is_symlink(),
                f"input must be a regular non-symlink file: {alias}",
            )
            inputs[alias] = str(input_path.resolve())
        if built["environment"].get("kind") == "container" and not args.host_process:
            from .container import command, result_document, run_owned

            effective = {
                **project,
                "build": {
                    **project.get("build", {}),
                    "builder_image": built["environment"]["builder_image"],
                },
            }
            arguments = [
                "run",
                str(project["root"]),
                "--input",
                str(args.input.resolve()),
                "--output",
                str(output),
                "--host-process",
                "--build-receipt",
                *built["_receipt"],
                "--gpu",
                "0",
            ]
            if operation is not None:
                arguments.append(f"--operation={operation}")
            for alias, path in inputs.items():
                arguments += ["--input-file", alias + "=" + path]
            for alias, media_type in input_file_media_types.items():
                arguments += ["--input-file-media-type", f"{alias}={media_type}"]
            output.parent.mkdir(parents=True, exist_ok=True)
            mounts = {args.input.resolve(): True}
            mounts.update({Path(path): True for path in inputs.values()})
            mounts[output.parent] = False
            result = run_owned(
                command(
                    effective,
                    repository=repository,
                    arguments=arguments,
                    source_sha=built["source_sha"],
                    extra_mounts=mounts,
                    recorded_docker_device=built["environment"].get("docker_device"),
                )
            )
            require(
                result.returncode == 0,
                f"container inference failed: {result.stderr or result.stdout}",
            )
            return result_document(result.stdout)
        from .admission import local_environment, verify_providers

        environment = local_environment(project, built)
        verify_providers(
            built,
            environment=environment,
            output=project["root"]
            / ".pnms/checks"
            / uuid.uuid4().hex
            / "providers.json",
        )
        return run_bundle(
            bundle,
            args.input,
            output,
            inputs=inputs,
            input_file_media_types=input_file_media_types,
            environment=environment,
            operation=operation,
            repository=repository,
        )
    port = (
        args.port
        if args.port is not None
        else project.get("serve", {}).get("port", 8080)
    )
    require(type(port) is int, "port must be an integer in 1..65535")
    require(1 <= port <= 65535, "port must be 1..65535")
    if args.dev and project["runtime"] == "python":
        from .python import serve_project
        from .service import _available

        _available(port)
        return serve_project(
            project,
            repository=repository,
            dev=True,
            port=port,
            workspace=output,
            skip_build=args.skip_build,
        )
    from .service import serve

    return serve(
        project,
        built,
        repository=repository,
        output=output,
        port=port,
        dev=args.dev,
        skip_build=args.skip_build,
        env_names=env_names,
    )


def _terminate(_signal, _frame):
    raise KeyboardInterrupt()


def main(argv=None):
    args = parser().parse_args(argv)
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        result = execute(args)
        status = result.pop("_exit_code", 0) if isinstance(result, dict) else 0
        print(json.dumps(result, indent=2, default=str, allow_nan=False))
        return status
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"pnms: {error}", file=sys.stderr)
        return getattr(error, "exit_code", 2)
    finally:
        signal.signal(signal.SIGTERM, previous)
