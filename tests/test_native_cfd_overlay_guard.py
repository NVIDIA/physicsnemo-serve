from __future__ import annotations

import copy
from pathlib import Path

import pytest

from qa.native_inference import cfd_overlay_guard as guard


def fixture():
    before = {
        "python": "3.12",
        "system": "Linux",
        "machine": "x86_64",
        "torch_cuda": "13.1",
        "protected": {
            "torch": {"version": "2.10.0", "files": [{"sha256": "real-base-hash"}]}
        },
        "packages": {"torch": {"version": "2.10.0", "requires": []}},
    }
    after = copy.deepcopy(before)
    after["protected"][guard.PROVIDER] = {
        "version": "0.0.2",
        "files": [{"sha256": "new-provider"}],
    }
    after["packages"].update(
        {
            name: {"version": version, "requires": []}
            for name, version in guard.OVERLAY_VERSIONS.items()
        }
    )
    contract = {
        key: before[key] for key in ("python", "system", "machine", "torch_cuda")
    }
    contract.update(versions={"torch": "2.10.0"}, metadata_exceptions=[])
    native = guard.load_native_guard(
        Path(__file__).resolve().parents[1]
        / "native-inference/model-builder/images/verify_builder_environment.py"
    )
    return before, after, contract, native


def test_only_pinned_cfd_addition_is_allowed_without_changing_generic_builder_guard():
    before, after, contract, native = fixture()
    with pytest.raises(ValueError, match="protected NGC stack changed"):
        native.verify_environment(before, after, contract)
    result = guard.verify_overlay(before, after, contract, native_guard=native)
    assert result["status"] == "passed"
    assert result["protected"] == before["protected"]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda after: after["protected"]["torch"]["files"][0].update(
            sha256="replaced-library"
        ),
        lambda after: after["protected"].update(
            {"nvidia-unexpected": {"version": "1.0"}}
        ),
        lambda after: after["packages"]["pyvista"].update(version="0.46.0"),
        lambda after: after["protected"][guard.PROVIDER].update(version="0.0.3"),
    ],
)
def test_torch_mutation_unexpected_nvidia_and_wrong_overlay_versions_fail(mutation):
    before, after, contract, native = fixture()
    mutation(after)
    with pytest.raises(ValueError):
        guard.verify_overlay(before, after, contract, native_guard=native)


def test_cfd_dockerfile_uses_a_hashed_lock_for_pinned_provider_dependencies():
    root = Path(__file__).resolve().parents[1]
    recipe = (root / "qa/native_inference/cfd.Dockerfile").read_text(encoding="utf-8")
    copy_lock = next(
        line
        for line in recipe.splitlines()
        if line.startswith("COPY ") and line.endswith(" /tmp/cfd-overlay.lock")
    )
    _, source, _ = copy_lock.split()
    lock = (root / source).read_text(encoding="utf-8")
    versions = {}
    for line in lock.splitlines():
        if not line or line.startswith("#"):
            continue
        requirement, digest = line.split(" --hash=sha256:")
        name, version = requirement.split("==")
        assert len(digest) == 64
        int(digest, 16)
        versions[name] = version
    assert versions == {
        name: version
        for name, version in guard.OVERLAY_VERSIONS.items()
        if name != guard.PROVIDER
    }
