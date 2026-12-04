"""Full CFD image scientific qualification plus supervised service fault gates."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import time
import urllib.error
import urllib.parse

from native_release import (
    file_identity,
    read_json,
    relative,
    require,
    required_http_cases,
    verify_bundle,
    write_json,
)
from native_release_artifacts import seal_evidence
from native_release_faults import run_idle_crash, run_active_crash, reject_startup
from native_release_http_job import MemoryMonitor, ServiceJob
from native_release_job import environment
from qa.scripts import run_native_cfd_http_job as scientific

BEGIN = "NATIVE_RELEASE_BUILD_SUMMARY_BEGIN"
END = "NATIVE_RELEASE_BUILD_SUMMARY_END"
REFERENCE_UNAVAILABLE = "cfd_reference_unavailable"


class CFDReferenceUnavailable(ValueError):
    """The node cannot read the reference storage bound to the candidate."""


def verify_reference(record):
    require(
        isinstance(record, dict), "qualified CFD reference record must be an object"
    )
    path = Path(record["path"])
    expected = {key: record[key] for key in ("sha256", "size_bytes")}
    try:
        observed = file_identity(path)
    except (OSError, ValueError) as error:
        raise CFDReferenceUnavailable(
            f"qualified full CFD reference is unavailable on this node: {error}"
        ) from error
    if observed != expected:
        raise CFDReferenceUnavailable(
            f"qualified full CFD reference bytes changed: {path}"
        )
    return path


def verify_reference_dependencies(reference, input_root):
    try:
        manifest = read_json(reference)
    except OSError as error:
        raise CFDReferenceUnavailable(
            f"qualified full CFD reference is unavailable on this node: {error}"
        ) from error

    def check(path, record):
        expected = {key: record[key] for key in ("sha256", "size_bytes")}
        try:
            scientific.verify_file(path, expected)
        except (OSError, scientific.FieldContractError) as error:
            raise CFDReferenceUnavailable(
                f"qualified CFD reference dependency is unavailable: {path}: {error}"
            ) from error

    report = manifest["report"]
    check(reference.parent / relative(report["path"]), report)
    for record in manifest.get("local_model_assets", {}).values():
        check(Path(record["path"]), record)
    for case in manifest["cases"]:
        for record in case["arrays"].values():
            check(reference.parent / relative(record["path"]), record)
        case_id = case["case_id"]
        pin = scientific.CASE_PINS[case_id]
        case_number = case_id.removeprefix("run_")
        case_root = input_root / case_id
        check(case_root / f"boundary_{case_number}.vtp", pin)
        check(
            case_root / f"drivaer_{case_number}.stl",
            {
                "sha256": pin["geometry_sha256"],
                "size_bytes": pin["geometry_size_bytes"],
            },
        )


def emit_summary(summary):
    print(BEGIN, flush=True)
    print(json.dumps(summary, sort_keys=True), flush=True)
    print(END, flush=True)


def verify_cfd_startup(proof, *, backend="aoti"):
    require(
        proof.get("status") == "passed"
        and proof.get("policy") == "expected-fp32-v1"
        and proof.get("session_load_count") == 2,
        "CFD readiness requires trusted expected-output model self-tests",
    )
    models = proof.get("models", [])
    require(
        len(models) == 2
        and {model.get("point_count") for model in models} == {60000, 8095},
        "CFD golden self-test must cover the full and exact tail sessions",
    )
    for model in models:
        comparison = model.get("comparison") or {}
        error = comparison.get("max_absolute_error")
        require(
            model.get("shape") == [1, model["point_count"], 4]
            and model.get("dtype") == "float32"
            and model.get("finite") is True
            and model.get("backend") == backend
            and comparison.get("rtol") == 1e-5
            and comparison.get("atol") == 1e-6
            and type(error) in (int, float)
            and math.isfinite(error)
            and error >= 0,
            "CFD golden self-test shape, numerical policy or comparison evidence differs",
        )
    return proof


class CFDJob(scientific.HTTPJob):
    def __init__(self, args, release):
        super().__init__(args)
        self.release = release
        self.workflow = release["workflow"]
        self.runs, self.results = [], {}
        self.monitor = None
        self.field_hashes = None
        self.summary.update(
            workflow=self.workflow,
            bundle_digest=release["bundle_digest"],
            target=release["target"],
            expected_cases=required_http_cases(release),
            qualification="native-cfd-full-service-v1",
        )

    def case(self, name, function):
        if self.monitor:
            self.monitor.phase = name
        return super().case(name, function)

    def preflight(self):
        verify_bundle(self.args.release_root)
        orchestration = read_json(self.args.release_root / "orchestration.json")
        try:
            verify_reference(orchestration["reference"])
        except CFDReferenceUnavailable:
            self.summary["failure_reason"] = REFERENCE_UNAVAILABLE
            raise
        deployment = super().preflight()
        self.summary["environment"] = environment(
            self.release["target"], backend=self.release["backend"]
        )
        self.monitor = MemoryMonitor()
        self.monitor.start()
        return deployment

    def ready(self, http, redis):
        registry = super().ready(http, redis)
        proof = (
            next(iter(registry.values()))
            .get("model_cache", {})
            .get("warmup", {})
            .get("self_test", {})
        )
        verify_cfd_startup(proof, backend=self.release["backend"])
        return registry

    def request(self, http, label, capture):
        run_id, result = super().request(http, label, capture)
        _, artifacts, _ = scientific.assert_result(
            result,
            run_id=run_id,
            source_sha=self.args.source_sha,
            image=self.args.image,
            artifact_root=Path(
                read_json(self.args.release_root / "deployment.json")["artifact_root"]
            ),
            capture_inputs=capture,
            backend=self.release["backend"],
            compilation_source_sha=self.summary["compilation_source_sha"],
            model_build_sources=self.summary.get("model_build_sources"),
        )
        values = {
            name: {key: artifacts[name][key] for key in ("sha256", "size_bytes")}
            for name in ("physical_fields", "standardized_fields")
        }
        if self.field_hashes is None:
            self.field_hashes = values
        require(
            values == self.field_hashes,
            "reused/recovered CFD request field bytes differ from the scientifically qualified first request",
        )
        # The scientific gate downloads the first two requests for evaluation.
        # Stream later requests to verify what the API actually serves.
        if label not in ("first", "second"):
            downloads = {}
            for name, descriptor in artifacts.items():
                query = urllib.parse.urlencode({"artifact": name})
                downloads[name] = http.download(
                    f"/v1/infer/{self.workflow}/{run_id}/results?{query}",
                    None,
                    descriptor,
                )
            write_json(self.root / label / "downloads.json", downloads)
        self.runs.append(run_id)
        self.results[run_id] = (label, result)
        return run_id, result

    completion = ServiceJob.completion


def service_gates(job, http, redis, deployment, registry):
    def malformed():
        try:
            http.json(
                f"/v1/infer/{job.workflow}/run", body={"parameters": []}, expected=202
            )
        except urllib.error.HTTPError as error:
            require(error.code in {400, 422}, "malformed request failed unexpectedly")
            return
        raise ValueError("malformed CFD request was accepted")

    job.case("malformed_request", malformed)

    def overlap():
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(job.request, http, "overlap-" + str(index), False)
                for index in range(2)
            ]
            values = [future.result() for future in futures]
        require(
            len({value[1]["payload"]["native"]["attempt"] for value in values}) == 2,
            "overlapping CFD requests shared an artifact attempt",
        )

    job.case("overlap", overlap)
    worker = next(iter(redis.registry().values()))
    replacement = job.case(
        "worker_restart", lambda: run_idle_crash(job, http, redis, False, worker)
    )
    job.case(
        "active_recovery",
        lambda: run_active_crash(job, http, redis, False, replacement),
    )

    # ResultsRole and scheduler release processing are asynchronous; one GET/POST
    # is never replayed while waiting for the existing commits to settle.
    def settled_completion():
        deadline = time.monotonic() + 30
        while True:
            try:
                return job.completion(redis)
            except ValueError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.2)

    job.case("final_completion", settled_completion)
    job.case(
        "admission_rejection",
        lambda: reject_startup(job, redis, deployment, kind="gpu"),
    )
    job.case(
        "tampered_model", lambda: reject_startup(job, redis, deployment, kind="model")
    )


def run(args):
    release_root = Path(os.environ["NATIVE_DEPLOYMENT_CONFIG"]).parent
    release = verify_bundle(release_root)
    deployment = read_json(release_root / "deployment.json")
    orchestration = read_json(release_root / "orchestration.json")
    require(
        release["workflow"] == scientific.WORKFLOW,
        "CFD preset workflow ID differs from the pinned scientific contract",
    )
    input_root = Path(orchestration["input_root"])
    try:
        reference = verify_reference(orchestration["reference"])
        verify_reference_dependencies(reference, input_root)
    except CFDReferenceUnavailable as error:
        emit_summary(
            {
                "schema_version": 1,
                "status": "failed",
                "failure_reason": REFERENCE_UNAVAILABLE,
                "error": f"{type(error).__name__}: {error}",
                "run_id": args.run_id,
                "source_sha": release["source_sha"],
                "image_digest": args.image,
                "workflow": release["workflow"],
                "bundle_digest": release["bundle_digest"],
            }
        )
        raise
    source = Path("/opt/native-release/source")
    cfg = scientific.parser().parse_args(
        [
            "--output",
            str(args.output),
            "--run-id",
            args.run_id,
            "--image",
            args.image,
            "--source-sha",
            release["source_sha"],
            "--release-root",
            str(release_root),
            "--profile",
            str(source / "qa/inference/cfd_parity_surface_run1_transolver.json"),
            "--request",
            str(
                source
                / "plugins/physicsnemo-cfd-surface-benchmark/examples/public_run_1_transolver_request.json"
            ),
            "--reference",
            str(reference),
            "--input-root",
            str(input_root),
            "--startup-timeout",
            str(deployment.get("startup_timeout_seconds", 300)),
            "--request-timeout",
            str(deployment.get("request_timeout_seconds", 1200)),
            "--shutdown-timeout",
            "300",
        ]
    )
    holder = []

    def factory(settings):
        job = CFDJob(settings, release)
        holder.append(job)
        return job

    try:
        scientific.run(cfg, job_factory=factory, qualify_service=service_gates)
    finally:
        if holder:
            job = holder[0]
            try:
                if job.monitor:
                    measurements = job.monitor.stop()
                    write_json(job.root / "memory.json", measurements)
                    job.summary["memory_evidence"] = file_identity(
                        job.root / "memory.json"
                    )
                    job.summary["memory"] = {
                        key: value
                        for key, value in measurements.items()
                        if key != "samples"
                    }
                job.save()
                seal_evidence(job.root, job.summary)
                job.summary["artifact_manifest"] = file_identity(
                    job.root / "manifest.json"
                )
                job.save()
            except BaseException as error:
                job.summary.update(status="failed", evidence_error=str(error))
                job.save()
                raise
            finally:
                emit_summary(job.summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--image", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
