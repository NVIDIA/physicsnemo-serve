"""Admit direct inference on the deployment's current GPU allocation."""

import os
from pathlib import Path
import subprocess
import sys

from .common import contained, read_json, require
from .service import _gpu_binding


def _cfd_minimum_free_mib(built):
    if built.get("bundle") is None:
        return None
    # The run command has already verified the selected bundle against its receipt.
    bundle = contained(built["root"], built["bundle"])
    descriptor = read_json(contained(bundle, "bundle.json"))
    if descriptor.get("adapter") != "transolver_surface":
        return None
    config = read_json(contained(bundle, descriptor["workflow"]["config"]))
    target = config.get("target")
    if target is None:
        # Legacy schema-one deployments have no available-memory policy.
        return None
    deployment = target.get("deployment") if isinstance(target, dict) else None
    minimum = (
        deployment.get("minimum_available_memory_mb")
        if isinstance(deployment, dict)
        else None
    )
    require(
        type(minimum) is int and 0 < minimum < 2**64,
        "CFD deployment requires a positive minimum_available_memory_mb",
    )
    return minimum


def local_environment(project, built):
    minimum_mib = _cfd_minimum_free_mib(built)
    binding = _gpu_binding(project, built)
    query = "name,compute_cap,driver_version,mig.mode.current,uuid"
    output_format = "csv,noheader"
    if minimum_mib is not None:
        query += ",memory.free"
        output_format += ",nounits"
    probe = subprocess.run(
        [
            "nvidia-smi",
            "--id=" + binding,
            "--query-gpu=" + query,
            "--format=" + output_format,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    rows = probe.stdout.strip().splitlines()
    require(
        probe.returncode == 0 and len(rows) == 1,
        "Cannot verify the current GPU target; check nvidia-smi and the allocation",
    )
    fields = [item.strip() for item in rows[0].split(",")]
    require(
        len(fields) == (6 if minimum_mib is not None else 5),
        "Invalid GPU target probe response",
    )
    name, capability, driver, mig, uuid = fields[:5]
    target = built["environment"]["gpu"]
    require(
        name == target["name"]
        and "sm" + capability.replace(".", "") == target["architecture"],
        f"GPU target differs from the compiled build ({target['name']} / {target['architecture']}); rebuild on this target",
    )
    require(
        driver == target.get("driver_version"),
        "GPU driver differs from the compiled build; rebuild and validate on this target",
    )
    inactive = {"disabled", "n/a", "[n/a]", "not supported", "[not supported]"}
    require(
        mig.lower() in inactive
        and target.get("mig_mode", "disabled").lower() in inactive,
        "MIG GPU targets are not supported by this build",
    )
    if minimum_mib is not None:
        require(uuid.lower() == binding.lower(), "GPU probe returned a different UUID")
        # nvidia-smi reports NVML free framebuffer memory in MiB.
        free = fields[5]
        require(free.isdecimal(), "Cannot verify available device memory")
        free_mib = int(free)
        require(
            free_mib >= minimum_mib,
            f"insufficient available device memory on {binding} "
            f"({free_mib} MiB free, requires {minimum_mib} MiB)",
        )
    return {**built.get("loader_environment", {}), "CUDA_VISIBLE_DEVICES": binding}


def verify_providers(built, *, environment, output):
    from . import compatibility, native

    location = (Path(built["root"]) / built["bundle"]).resolve()
    require(
        not Path(output).resolve().is_relative_to(location),
        "runtime provider evidence must be outside the sealed bundle",
    )
    selected = native.loader_environment(
        extra=[location / "workflow/lib", location / "workflow/lib64"]
    )
    selected.update(environment)
    loader = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    selected[loader] = os.pathsep.join(
        filter(
            None,
            [
                str(location / "workflow/lib"),
                str(location / "workflow/lib64"),
                selected.get(loader),
            ],
        )
    )
    return compatibility.verify(
        built.get("workflow", {}).get("compatibility"),
        python=Path(built["environment"]["python"]),
        library=contained(
            location,
            "workflow/lib/"
            + built.get("workflow", {}).get(
                "library_name", "libphysicsnemo_workflow.so"
            ),
        ),
        environment=selected,
        output=output,
    )
