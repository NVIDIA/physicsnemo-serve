"""Resolve one launch GPU without confusing CUDA and Docker device indices."""

import re
import subprocess
import sys

from .common import AppError, require


_SELECTOR = re.compile(r"[0-9]+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/-]+")
_FULL_GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_CUDA_UUID_PROBE = """
import ctypes
import sys
import uuid

def check(function, *arguments):
    status = function(*arguments)
    if status:
        sys.exit(f"{function.__name__} returned CUDA status {status}")

try:
    if sys.platform == "win32":
        driver = ctypes.WinDLL("nvcuda.dll")
    else:
        driver = ctypes.CDLL("libcuda.so.1")
    check(driver.cuInit, 0)
    if len(sys.argv) == 1:
        count = ctypes.c_int()
        check(driver.cuDeviceGetCount, ctypes.byref(count))
        ordinals = range(count.value)
    else:
        ordinals = (int(sys.argv[1]),)
    device = ctypes.c_int()
    payload = (ctypes.c_ubyte * 16)()
    for ordinal in ordinals:
        check(driver.cuDeviceGet, ctypes.byref(device), ordinal)
        check(driver.cuDeviceGetUuid_v2, ctypes.byref(payload), device)
        print("GPU-" + str(uuid.UUID(bytes=bytes(payload))))
except (OSError, AttributeError) as error:
    sys.exit(str(error))
"""


def physical_uuids(environment):
    try:
        observed = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        raise AppError(
            f"Could not query physical GPU UUIDs with nvidia-smi: {error}"
        ) from error
    require(
        observed.returncode == 0, "Could not query physical GPU UUIDs with nvidia-smi"
    )
    return observed.stdout.strip().splitlines()


def _physical_cuda_uuid(selector, environment):
    command = [sys.executable, "-I", "-c", _CUDA_UUID_PROBE]
    by_ordinal = isinstance(selector, int)
    if by_ordinal:
        require(selector < 2**31, "GPU index is outside the CUDA ordinal range")
        command.append(str(selector))
        selection = f"CUDA logical GPU {selector}"
    else:
        selection = f"CUDA GPU {selector}"
    try:
        # A fresh process lets the driver read the caller's exact mask and order
        # before CUDA initialization, without requiring Torch or the toolkit.
        observed = subprocess.run(
            command,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        raise AppError(f"Could not start the CUDA device probe: {error}") from error
    require(
        observed.returncode == 0,
        f"Cannot resolve {selection} under the current allocation. "
        f"Check GPU visibility and the local NVIDIA driver: {observed.stderr.strip()}",
    )
    if by_ordinal:
        uuid = observed.stdout.strip()
    else:
        prefix = "GPU-" + selector[4:].lower()
        matches = [
            device
            for device in observed.stdout.splitlines()
            if device.startswith(prefix)
        ]
        require(
            len(matches) == 1,
            "GPU selector is outside current allocation or matches more than one device",
        )
        uuid = matches[0]
    require(
        uuid.startswith("GPU-") and uuid in physical_uuids(environment),
        "Selected CUDA device does not identify a full physical GPU; "
        "select a full GPU UUID from the current allocation",
    )
    return uuid


def launch_binding(
    requested,
    environment,
    *,
    docker,
    cuda_ordinal=False,
    recorded=None,
    recorded_docker_device=None,
    auto_select_single_gpu=False,
):
    """Return a Docker device selector or an immutable host GPU binding.

    Use cuda_ordinal to resolve a numeric selector with the local CUDA driver
    even for Docker launches without a CUDA visibility mask.
    """
    selector = str(requested).removeprefix("cuda:") if requested is not None else None
    visible = environment.get("CUDA_VISIBLE_DEVICES")
    use_docker_device = (
        selector is None and docker and recorded_docker_device is not None
    )
    if use_docker_device:
        selector = recorded_docker_device
    if visible is None:
        binding = selector
        if binding is None and auto_select_single_gpu:
            devices = physical_uuids(environment)
            require(
                len(devices) == 1,
                "Select one currently available GPU with --gpu or CUDA_VISIBLE_DEVICES",
            )
            binding = devices[0]
        require(
            binding is not None, "Select one GPU with --gpu or CUDA_VISIBLE_DEVICES"
        )
        require(_SELECTOR.fullmatch(binding), "Select one GPU by index or UUID")
        if (not docker or cuda_ordinal) and binding.isdecimal():
            return _physical_cuda_uuid(int(binding), environment)
        if (
            not docker
            and binding.startswith("GPU-")
            and not _FULL_GPU_UUID.fullmatch(binding)
        ):
            return _physical_cuda_uuid(binding, environment)
        return binding

    allocation = [part.strip() for part in visible.split(",")]
    if "-1" in allocation:
        # CUDA exposes devices listed before the invalid-device terminator.
        allocation = allocation[: allocation.index("-1")]
    require(all(allocation) and allocation, "CUDA GPU allocation is disabled")
    require(
        all(_SELECTOR.fullmatch(part) for part in allocation),
        "CUDA GPU allocation must contain GPU ordinals or UUIDs",
    )
    require(
        not (use_docker_device and selector.isdecimal()),
        "Recorded Docker GPU index cannot identify a CUDA device in the current "
        "allocation. Select one allocated GPU with --gpu",
    )
    if selector is None:
        require(
            len(allocation) == 1 or recorded in allocation,
            "Select one allocated GPU with --gpu",
        )
        ordinal = 0 if len(allocation) == 1 else allocation.index(recorded)
    elif selector.isascii() and selector.isdecimal():
        ordinal = int(selector)
        require(ordinal < len(allocation), "GPU index is outside current allocation")
    elif selector != visible and _FULL_GPU_UUID.fullmatch(selector):
        return _physical_cuda_uuid(selector, environment)
    else:
        require(selector in allocation, "GPU selector is outside current allocation")
        ordinal = allocation.index(selector)

    binding = allocation[ordinal]
    if binding == visible and (
        _FULL_GPU_UUID.fullmatch(binding) or (docker and not binding.isdecimal())
    ):
        # A full UUID already pins the only allocated GPU. Docker can
        # resolve an abbreviated selector on the daemon's host.
        return binding
    # CUDA can stop enumerating at an invalid mask entry. Probe the original
    # allocation before narrowing it, including when the chosen slot is a UUID.
    return _physical_cuda_uuid(ordinal, environment)
