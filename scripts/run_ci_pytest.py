# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the Linux pytest suites and record their full node IDs and outcomes."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

SERIAL_FILES = ("tests/test_pnms_native.py", "tests/test_pnms_cfd.py")


class CaseResults:
    def __init__(self, output):
        self.output = Path(output)
        self.reports = []

    def record(self, report, stage):
        result = {
            "nodeid": report.nodeid,
            "stage": stage,
            "outcome": report.outcome,
        }
        if hasattr(report, "wasxfail"):
            result["xfail"] = report.wasxfail
        elif report.skipped:
            reason = report.longrepr
            result["reason"] = (
                reason[2] if isinstance(reason, (list, tuple)) else str(reason)
            )
        self.reports.append(result)

    def pytest_runtest_logreport(self, report):
        self.record(report, report.when)

    def pytest_collectreport(self, report):
        if not report.passed:
            self.record(report, "collect")

    def pytest_sessionfinish(self):
        reports = sorted(self.reports, key=lambda item: (item["nodeid"], item["stage"]))
        self.output.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")


def pytest_addoption(parser):
    parser.addoption("--ci-case-results", metavar="PATH")


def pytest_configure(config):
    output = config.getoption("--ci-case-results")
    # xdist forwards the worker reports to this controller.
    if output and not hasattr(config, "workerinput"):
        config.pluginmanager.register(CaseResults(output))


def run_pytest(selection, options, evidence, name):
    with TemporaryDirectory(
        prefix=f"pytest-{name}-", dir=os.getenv("RUNNER_TEMP")
    ) as temp:
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "scripts.run_ci_pytest",
            f"--ci-case-results={evidence / name}.json",
            f"--junitxml={evidence / name}.xml",
            f"--basetemp={Path(temp) / 'pytest'}",
            "--durations=20",
            *options,
            *selection,
        ]
        return subprocess.run(
            command, env={**os.environ, "TMPDIR": temp}, check=False
        ).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("python", "sdk"))
    parser.add_argument("--workers", choices=(1, 4), type=int, default=4)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    evidence = args.evidence.resolve()
    evidence.mkdir(parents=True, exist_ok=True)

    if args.suite == "python":
        selection = [
            "tests",
            "python/e2s_tools",
            "qa/scripts/test_rust_io_benchmark.py",
        ]
        # Backend compilation checks run in inference-cpu with CMake installed.
        options = ["-v", "--ignore=tests/test_native_image_backends.py"]
    else:
        selection = sorted(str(path) for path in Path("tests").glob("test_pnms*.py"))
        options = ["-q", "-o", "xfail_strict=true"]

    if args.workers == 1:
        return run_pytest(selection, options, evidence, "serial-control")

    parallel_status = run_pytest(
        [path for path in selection if path not in SERIAL_FILES],
        [
            *options,
            "-n",
            str(args.workers),
            "--dist=load",
            "--max-worker-restart=0",
            *(f"--ignore={path}" for path in SERIAL_FILES),
        ],
        evidence,
        "parallel",
    )
    serial_status = run_pytest(SERIAL_FILES, options, evidence, "serial-fixtures")
    return parallel_status or serial_status


if __name__ == "__main__":
    raise SystemExit(main())
