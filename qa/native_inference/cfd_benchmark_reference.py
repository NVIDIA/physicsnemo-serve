"""Import-light reference and cache gates shared by matched CFD QA tools."""

from __future__ import annotations

import json
from pathlib import Path

from qa.scripts.cfd_parity_contract import read_json_object, sha256_file


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_fresh_metric_cache(artifact_root, run_id, previous_runs):
    """Bind the cache to an attempt the plugin created for this HTTP request."""
    require(
        Path(run_id).name == run_id and run_id not in {".", ".."},
        "invalid Python artifact run identity",
    )
    run_root = artifact_root / run_id
    require(
        run_id not in previous_runs and run_root.is_dir() and not run_root.is_symlink(),
        "Python metric-cache run directory must be fresh",
    )
    # The pinned plugin creates each attempt with mkdtemp and exclusively
    # creates its output directory before launching the provider.
    attempts = list(run_root.glob("physicsnemo-cfd-surface-attempt-*"))
    require(
        len(attempts) == 1 and attempts[0].is_dir() and not attempts[0].is_symlink(),
        "expected exactly one fresh Python metric-cache attempt",
    )
    attempt = attempts[0]
    config_path = attempt / "resolved_config.json"
    require(
        config_path.is_file() and not config_path.is_symlink(),
        "Python attempt is missing its resolved config",
    )
    config = read_json_object(config_path)["run"]
    output = attempt / "benchmark-output"
    cache = config["metrics_cache"]
    cache_path = output / "metrics_cache"
    require(
        Path(config["output_dir"]) == output
        and output.is_dir()
        and not output.is_symlink(),
        "benchmark output escaped the fresh attempt",
    )
    require(
        Path(cache["path"]) == cache_path and not cache_path.is_symlink(),
        "unexpected shipped metric cache path",
    )
    require(cache["enabled"] is True, "the shipped plugin metric cache policy changed")


def qualified_reference(path):
    """Bind captured reports to a completed full-case qualification receipt."""
    fields = read_json_object(path)
    root = path.parent.parent
    receipt = read_json_object(root / "build-receipt.json")
    summary = read_json_object(root / "summary.json")
    require(
        receipt.get("status") == "passed"
        and receipt.get("qualification") == "full-run1-fields-and-metrics-v1",
        "reference qualification did not pass",
    )
    require(
        receipt.get("summary_sha256") == sha256_file(root / "summary.json")
        and summary.get("status") == "passed",
        "qualified summary hash/status differs",
    )
    require(
        fields.get("source_sha") == receipt.get("source_sha")
        and fields.get("image") == receipt.get("builder_image"),
        "reference source/image differs from qualified receipt",
    )
    report_path = (path.parent / fields["report"]["path"]).resolve()
    require(
        report_path.is_relative_to(path.parent.resolve()),
        "reference report escaped its capture directory",
    )
    require(
        sha256_file(report_path) == fields["report"]["sha256"]
        and report_path.stat().st_size == fields["report"]["size_bytes"],
        "reference report bytes differ",
    )
    return json.loads(report_path.read_text()), {
        "fields_sha256": sha256_file(path),
        "report_sha256": sha256_file(report_path),
        "compilation_source_sha": receipt["source_sha"],
        "builder_image": receipt["builder_image"],
    }
