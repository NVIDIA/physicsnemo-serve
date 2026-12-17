# PhysicsNeMo-Serve

PhysicsNeMo-Serve is a GPU inference service for Physics AI, offered alongside a native SDK for embedded inference. It supports weather models and computer-aided engineering (CAE/CFD) workflows, enabling deployment as a cloud service or embedded library.

The Service runs Python inference workflows as a **cloud service**, with multi-GPU scheduling, distributed workers, and optional publication of results to cloud storage. Clients can discover workflows, submit inference requests, track execution, and retrieve outputs through a common API.

Companion tools help developers build and package applications, export supported models for native inference, and integrate the C++ Inference SDK as an **embedded library**. Choose a **cloud service or embedded library** to match how your application consumes inference.

## Core Functionality

- **Serve inference through REST APIs.** Discover workflows, inspect request schemas and readiness, submit runs, and retrieve status and results.
- **Coordinate GPU execution.** Schedule Python workflows across GPU workers, with distributed execution and multi-instance deployment options.
- **Manage inference outputs.** Serve result artifacts and optionally publish them to S3-compatible storage or Azure Blob Storage, with a Rust-backed Zarr I/O option for Earth2Studio workflows.
- **Develop and package applications.** Use the `pnms` CLI to initialize, check, build, run, and serve Python or C++ applications.
- **Build for embedded inference.** Export supported models with Model Builder and load compiled model packages through the C++ Inference SDK as an embedded library.

## Quick Start

Choose a cloud service or embedded library:

| Deployment mode | Best for | Entry point |
| --- | --- | --- |
| **Cloud service** | Serving inference through REST APIs with orchestration and GPU workers | [Cloud service deployment guide](docs/lepton-deployment.md) |
| **Embedded library** | Loading compiled models directly from application code through the C++ API | [Native inference guide](native-inference/README.md) |

For the cloud service, build the service container:

```bash
docker build -f Dockerfile.physicsnemo-serve.runtime-base -t physicsnemo-serve-runtime-base .
docker build -f Dockerfile.physicsnemo-serve.scicomp-rust-slim -t physicsnemo-serve .
```

Additional getting-started paths:

- **Develop and package a Python or C++ application** — use the common [`pnms` CLI](application-cli/README.md) for init, check, build, run and serve. Native local builds and inference work in a GPU-node venv without Docker or Lepton; release-image packaging uses Docker.
- **Export a model for native inference** — see [PhysicsNeMo Model Builder and C++ Inference SDK](native-inference/README.md) for the development builder, model packages and standalone C++ SDK.
- **Use a cloud service** — see [onboarding.md](docs/onboarding.md) for REST API examples (list workflows, submit runs, fetch results)
- **Author a new plugin** — see [plugin-authoring-guide.md](docs/plugin-authoring-guide.md) for layout, hooks, and local validation
- **Ask an AI agent to integrate a model** — use the portable [`model-plugin`](.agents/skills/model-plugin/SKILL.md) skill
- **Understand the cloud service** — see [inference-service-user-guide.md](docs/inference-service-user-guide.md) for architecture, configuration, and cloud service deployment (including Lepton.AI)

## Core Pieces

- `crates/inference_server`
  - REST API for workflow discovery, schema/readiness inspection, run submission, status, and results
- `crates/worker-runtime`
  - Rust role workers for `prepare`, `prefetch`, `scheduler` (including fanout expansion), `collect`, `postprocess`, `publish`, and `results`
- `crates/e2s_zarr_io`
  - Rust-backed Zarr IO backend for Earth2Studio
- `crates/scicomp-rq`
  - Redis Streams–based distributed task queue for scientific computing pipelines
- `crates/physicsnemo-serve-cmd`
  - Optional one-shot manifest plugin runner using a packaged or external Python runtime
- `scripts/inference_worker.py`
  - Python execute worker for plugin hooks
- `scripts/plugin_dev.py`
  - scaffold, validate, local check, and local stack tooling for plugins

## Standalone direct inference

The `physicsnemo-serve` command runs one compatible external manifest plugin
without Redis, the REST inference server, worker processes, or a scheduler. Its
packaged form appends a locked CPython runtime to the executable and extracts
that runtime into a content-addressed cache on first use. A thin binary can
instead use a customer-managed, plugin-specific Python environment selected
with `--runtime-dir`.

```bash
./dist/physicsnemo-serve infer \
  --runtime-dir /opt/physicsnemo-runtimes/customer-plugin \
  --plugin /path/to/plugin \
  --request request.json \
  --output-dir outputs \
  --device 0
```

The direct runner supports JSON plugins using `simple`,
`prefetch`/`default`, `postprocess`, and single-item `batch` profiles.
Fanout (`fanout_items`), publication, multipart ingress, and custom framework
stages are rejected explicitly. See
[`crates/physicsnemo-serve-cmd/README.md`](crates/physicsnemo-serve-cmd/README.md)
for runtime assembly and packaging instructions.

The existing `inference_server`, distributed `worker-runtime`, Redis
configuration, Dockerfiles, and Python inference worker remain supported for
cloud service deployment.

## Cloud Output Publication

PhysicsNeMo-Serve can publish a workflow's primary output artifact to S3-compatible
object storage or Azure Blob Storage. Publication is disabled by default and is
enabled from the runtime config referenced by
`PHYSICSNEMO_SERVE_RUNTIME_ENVS_CONFIG`. The container entrypoint defaults that
variable from `WORKER_RUNTIME_CONFIG`; a caller-only `WORKER_RUNTIME_CONFIG`
override also replaces the image's baked-in default server config path. An
explicit non-default `PHYSICSNEMO_SERVE_RUNTIME_ENVS_CONFIG` remains the
server-specific override.

S3 or S3-compatible storage:

```json
{
  "output_publication": {
    "enabled": true,
    "storage": {
      "type": "s3",
      "bucket": "forecast-bucket",
      "prefix": "outputs",
      "region": "us-east-1",
      "endpoint": "https://s3.us-east-1.amazonaws.com"
    }
  }
}
```

Azure Blob Storage:

```json
{
  "output_publication": {
    "enabled": true,
    "storage": {
      "type": "azure",
      "container": "forecast-results",
      "prefix": "outputs",
      "endpoint": "https://account.blob.core.windows.net"
    }
  }
}
```

Keep credentials out of config files. Provide them through deployment
environment variables or secret managers:

- S3: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, optional
  `AWS_SESSION_TOKEN`, and optional `AWS_REGION`/`AWS_DEFAULT_REGION`.
- S3-compatible endpoints may also use `S3_ENDPOINT_URL` if `endpoint` is not
  set in config.
- Azure: `AZURE_STORAGE_ACCOUNT` or `AZURE_STORAGE_ACCOUNT_NAME`, plus
  `AZURE_STORAGE_ACCOUNT_KEY` or `AZURE_STORAGE_ACCESS_KEY`. SAS tokens and
  default Azure credentials are also supported where available.

Upload performance is configured separately on the `publish` role:

```json
{
  "roles": {
    "publish": {
      "config": {
        "max_concurrent_files": 96,
        "multipart_threshold_bytes": 67108864,
        "multipart_part_size_bytes": 16777216,
        "multipart_max_concurrency": 4,
        "client_options": {
          "timeout_secs": 300,
          "connect_timeout_secs": 10,
          "pool_max_idle_per_host": 192
        },
        "retry": {
          "max_retries": 10,
          "timeout_secs": 300
        }
      }
    }
  }
}
```

`max_concurrent_files` controls parallel uploads for directory artifacts such as
Zarr stores. The multipart settings apply to large single-file artifacts such as
NetCDF or HDF5.

## Docs

See [docs/README.md](docs/README.md) for the full documentation index. Start with:

- [onboarding.md](docs/onboarding.md) — shortest entry point for service consumers and plugin authors
- [plugin-authoring-guide.md](docs/plugin-authoring-guide.md) — plugin layout, hooks, and local validation
- [inference-service-user-guide.md](docs/inference-service-user-guide.md) — architecture, configuration, and cloud service deployment (including Lepton.AI)

## Upcoming Changes & Roadmap

We are continuously improving `physicsnemo-serve`. Here is what we're currently working on and what's coming next:


### Planned Features
- [ ] **Request Fusion for Weather Models:** Fuse batched weather-model requests with the same forecast start timestamp and data source to minimize execution overhead and improve compute efficiency.
- [ ] **Intelligent GPU Selection:** Upgrading GPU selection strategy beyond simple Round-Robin to dynamic, load-aware routing.

## Contributors

This project is currently not accepting contributions.

## License

PhysicsNeMo-Serve is provided under the Apache License 2.0, refer to the [LICENSE file](LICENSE) for full license text.

The licensing map below identifies the repository license and retained component
license files:

| Scope | License | License-file path |
| --- | --- | --- |
| PhysicsNeMo-Serve first-party code, except where a file carries a separate notice | Apache-2.0 | [LICENSE](LICENSE) (full terms) |
| `scicomp-rq` Redis Streams queue library and Python bindings | Apache-2.0 | [crates/scicomp-rq/LICENSE](crates/scicomp-rq/LICENSE) (full terms and NVIDIA copyright notice) |
| Native C++ inference runtime and SDK | Apache-2.0 | [native-inference/cpp-runtime/LICENSE](native-inference/cpp-runtime/LICENSE) (full terms and 2026 NVIDIA copyright notice) |
| Native Transolver geometry and inference workflow | Apache-2.0 | [native-inference/workflows/transolver/LICENSE](native-inference/workflows/transolver/LICENSE) (full terms and 2026 NVIDIA copyright notice) |

The root [LICENSE](LICENSE) is the shared full-text reference for first-party
Apache-2.0 code. The `scicomp-rq` copy is retained for distribution of that package.
Both native-inference license files contain the complete Apache-2.0 text and a
2026 NVIDIA CORPORATION & AFFILIATES copyright notice. The runtime's license file
is also installed with the SDK.
Retained upstream copyright, license, and attribution notices continue to apply
to their respective files. Third-party dependency notices are collected in
[.licenses/licenses.txt](.licenses/licenses.txt). The
[ML/native dependency map](#ml-and-native-dependencies) identifies versions and
distribution roles, including PyTorch/ATen and CUTLASS code compiled into the
exact-attention plugin whose notices must accompany distributed outputs.

### ML and native dependencies

| Component | Applicable version/source | License | Distribution role |
| --- | --- | --- | --- |
| PyTorch / LibTorch | `2.10.0+cu130` (E2S), `2.10.0+cu128` (CFD), `2.10.0a0+a36e1d39eb.nv26.1.42222806` (native builder) | BSD-3-Clause, with ATen/CUTLASS notices | Installed ML runtime; LibTorch linked by AOTI/workflow outputs; ATen templates compiled into the exact-attention plugin. |
| CUTLASS | `4.3.1`, commit `f88806b1e31dfa579842638740216dd41fc6c588` | BSD-3-Clause for the C++ headers used here | Templates compiled into the exact-attention plugin. |
| Earth2Studio | `0.20.0` | Apache-2.0 | Separately installed forecast/model/data package. |
| Microsoft Aurora | `2.0.1` | MIT | Separately installed model implementation for the Earth2Studio Aurora workflow. |
| PhysicsNeMo | `2.2.2` (service-mode Earth2Studio), `2.1.1` (binary-mode Earth2Studio, CFD, and native builder) | Apache-2.0 | Separately installed ML/runtime/export package. |
| PhysicsNeMo-CFD | `0.0.2`, commit `921f14dc2ac14c04aabffaba3290deb792379dd8` | Apache-2.0 | Separately installed CFD workflow package. |
| ONNX | `1.18.0` (native builder), `1.20.1` (retained fixture producer), `1.22.0` (E2S/CFD) | Apache-2.0, with bundled notices | Export/import tooling; an ONNX model alone does not redistribute the ONNX implementation. |
| ONNX Runtime | User-selected through `PNMIR_ONNXRUNTIME_ROOT`; not pinned | MIT | Optional linked native runtime. |
| Warp | `1.15.0` | Apache-2.0 | Installed `warp-lang`; native workflow also uses its headers and links `warp.so`. |

The [third-party inventory](.licenses/licenses.txt) contains upstream links,
copyright notices and full license texts for these components. This named map
does not inventory every transitive dependency or component of a GPU base image.
Separately installing a dependency differs from copying its implementation or
compiling templates into a binary. Distributing an environment or image that
contains that dependency also redistributes it. Keep applicable licenses and
bundled notices with shipped implementation code and libraries, including code
incorporated into generated model payloads. See
[shipping exact-plugin notices](native-inference/cpp-runtime/README.md#shipping-exact-plugin-notices)
for the native SDK's installed notice files and redistribution instructions.

This project will download and install additional third-party open source software projects. Review the license terms of these open source projects before use. In particular, note that NVIDIA does not release docker images or host this service. If you choose to do either, also inspect the default Dockerfile provided (and any changes you make) and ensure you comply with any additional licensing terms.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials.  Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses.  You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.
