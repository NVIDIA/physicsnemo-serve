---
name: model-plugin
description: Creates and validates a PhysicsNeMo Serve application for a user's model or checkpoint, choosing between a Python plugin and native C++ inference with AOTI or TensorRT. Use when asked to onboard, bring, add, integrate, deploy, run, or serve a model through PhysicsNeMo Serve, or to create a model plugin or native application.
license: Apache-2.0
compatibility: Requires repository file access and Python 3. Native builds require Linux x86_64, CUDA, CMake, C++20, and a supported GPU/backend toolchain; H100 tests run on the configured remote host.
metadata:
  repository: physicsnemo-serve
  category: model-serving
---

# Model Plugin

Create a production-oriented PhysicsNeMo Serve application. Choose the Python
plugin architecture or native C++ inference from the complete workflow
requirements; do not choose based only on the model's origin. Use `pnms` as the
primary application interface. Use `scripts/plugin_dev.py` only for advanced
plugin options or lower-level diagnostics not exposed by `pnms`.

## 1. Inspect before changing files

1. Read `application-cli/README.md`. For the selected architecture, also read
   `docs/plugin-authoring-guide.md` or `docs/native-workflow-user-guide.md`.
2. Inspect one or two Python plugins or native applications with requirements
   closest to the requested model. Do not treat a single example as universal.
3. Check the working tree and preserve unrelated user changes.
4. Determine whether the requested application directory already exists. Never use
   `--force` or replace it without explicit user approval.

## 2. Establish the model contract

Infer answers from the request and existing model code. Ask only for information
that remains unknown and materially affects implementation:

- plugin/model name and checkpoint or package location
- model loading API, integration framework, and model-specific dependency extras
- checkpoint provenance, access requirements, and license restrictions
- required data sources and their dependency or credential requirements
- request fields, input files, shapes, dtypes, and validation rules
- response payload and output artifacts
- whether the model is exportable through Model Builder to AOTI or TensorRT
- whether tensor names and shapes are static and all native inputs and outputs
  can use contiguous FP32
- preprocessing, postprocessing, custom operators, and Python-only dependencies
- target runtime, backend, platform, and executor class
- resource limits only when they are measured, documented, or supplied by the
  user
- whether requests need batching, fanout, postprocessing, or multipart ingress
- whether model weights may be downloaded and whether network access is allowed
- secrets or credentials required at runtime

Never put credentials, tokens, or private model data in committed files.

Treat the user's explicit requirements and any supplied model interface as the
contract. Inventory:

- request fields, accepted values, constraints, and defaults
- response schema and response envelope
- artifact names, media types, and primary or secondary designation
- pipeline and runtime behavior
- startup warmup and readiness behavior
- caching and cleanup semantics
- error behavior

Do not silently change an explicit requirement. Ask before tightening schemas or
validation, adding manifest defaults, changing artifact exposure, or rejecting
inputs accepted by the supplied interface merely because a different contract
appears preferable.

## 3. Choose the smallest suitable design

### Choose Python or native

Prefer a Python plugin when the full workflow depends on Python libraries,
Earth2Studio orchestration or data sources, dynamic shapes or dtypes, rapid
scientific iteration, scheduler batching, fanout, publication, or Python
postprocessing and visualization.

Choose native C++ inference only when:

- Model Builder supports the model and selected AOTI or TensorRT backend
- every model has static contiguous FP32 inputs and outputs
- the request and response fit the `tensor.v1` adapter, or all domain-specific
  preprocessing and postprocessing can be implemented and qualified in a
  source-linked `custom.v1` C++ adapter
- the fixed `schedule -> execute(native_workflow) -> results` pipeline is
  sufficient
- the required custom operators and target GPU/toolchain can be qualified

Do not port a Python workflow merely because its neural-network core is
exportable. Consider its data acquisition, rollout, aggregation, output formats,
and operational behavior. Earth2Studio applications should normally remain
Python when they rely on Earth2Studio's workflow, data, ensemble, Zarr, or
plotting facilities; a narrowly scoped Earth2Studio model can still use native
inference if its complete application satisfies the native contract.

For native applications, select:

- `tensor` when request fields or admitted raw FP32 files map directly to model
  tensors and model outputs map directly to response fields or raw artifacts
- `custom` when preprocessing, postprocessing, operations, or artifact creation
  require C++
- `aoti` by default when it supports the export and deployment target
- `tensorrt` only when its toolchain, native SDK, operators, and numerical
  behavior are supported and qualified

Distinguish native model tensor names, response fields, registered artifact
names, and artifact filenames. With the tensor adapter, mapping a model output
to a response field does not rename the raw artifact: a raw model output named
`output` is written as `output.f32`. If an exact requested filename conflicts
with tensor-adapter behavior, explain the conflict before changing the model
contract or selecting a custom adapter.

### Python plugin design

Choose a Python pipeline profile:

- `simple`: `prepare -> execute -> results`; default for ordinary inference
  that needs no scheduler.
- `default` or `prefetch`: use when scheduler-backed prefetching is required.
- `postprocess`: use when final shaping or result operations belong in a
  separate postprocess stage.
- `batch`: use when compatible requests can share execution.
- `ensemble`: use for fanout such as ensembles, parameter sweeps, or Monte Carlo.

Use JSON ingress unless the request contains uploaded files. Use
`multipart/form-data` for uploads.

Use an existing Python runtime profile when it supplies the model's dependencies.
Otherwise start with explicit custom executor classes as described in the
authoring guide. Do not add a reusable runtime profile solely for one unproven
plugin.

Separate dependency layers when selecting the runtime:

- repository tooling dependencies used to inspect and validate the plugin
- integration-framework dependencies such as Earth2Studio
- model-specific extras and upstream libraries
- data-source dependencies
- hardware-specific PyTorch, CUDA, TensorRT, or compiler dependencies

A third-party model exposed through an integration framework still requires
that framework. Install only the extras needed by the selected model; for
example, an Earth2Studio AIFS model and an Earth2Studio Aurora model require
different model extras even though both import from `earth2studio.models`.
Do not assume the repository's FCN/DLWP/FCN3 Earth2Studio runtime supports
other models, and do not add potentially conflicting extras to a shared runtime.
Use a separate pinned environment when the existing runtime does not exactly
match the model, data source, and hardware stack. Review the model checkpoint's
license before downloading or packaging it.

For Python, follow the resource convention of comparable plugins in the same
runtime family. Do not invent `device_kind`, `gpus_required`, `memory_mb`,
`cpu_cores`, or tags merely to make requirements look explicit. Runtime
executor classes and deployment defaults are authoritative when that is the
repository pattern. Leave `resources.defaults` empty or omit it when comparable
plugins do. Add a manifest resource override only when scheduling requires it
and the value comes from an existing calibrated profile, measured evidence,
repository documentation, or an explicit user requirement. Return a dynamic
`resource_profile` from `prepare()` only when requirements genuinely vary by
request. For native applications, use the measured build target and deployment
admission policy instead of inventing a portable GPU claim.

For Python, prefer the typed class API:

- dataclass input and output models
- `PluginWorkflow.prepare()` for normalization and scheduling hints
- `PluginWorkflow.run()` for ordinary inference
- `PluginWorkflow.run_batch()` only when shared batch setup is valuable
- `PluginWorkflow.postprocess()` only when a distinct final stage is needed

For expensive model loading, use `cache_scope = "process"`,
`prepare_model_cache(ctx)`, and `warmup(ctx)` according to the documented
lifecycle. Keep reusable model/package objects on the workflow instance. Do not
retain request IDs, request inputs, output paths, or other request-scoped state;
clear any unavoidable temporary state in `cleanup_request()`.

Prefer lifecycle facilities and patterns from the closest proven neighboring
application, including `cache_preserve_attributes`, inherited
`cleanup_request()`, and shared cleanup helpers where applicable. Do not add
lazy model loading when startup warmup intentionally makes readiness fail if the
model cannot load. Add custom cleanup only for resources the established pattern
does not handle correctly; document that need and test successful, failed, and
repeated requests plus final worker shutdown. Document why loading is eager or
lazy, what readiness proves, which objects survive between requests, and what
final shutdown releases.

### Native lifecycle and contracts

A native deployment serves one compiled workflow with one selected backend.
Model sessions and workflow state remain resident in the C++ host across
requests. Put reusable state in `Workflow::initialize()` or owned workflow
members and request-specific state in `Workflow::run()`. Do not retain borrowed
request contexts, inputs, or result storage after `run()` returns.

Native applications require explicit request and response schemas, independent
model self-test fixtures, workflow startup fixtures, and a qualification plan
derived from supported operations, input modes, meaningful boundaries, and
model-specific risks. Keep expected outputs independent from the model export
example, explain why the selected cases are sufficient, and include every
supported HTTP operation. Every generated fixture must be referenced by a
self-test or qualification case; remove unused fixtures. For raw or multipart
inputs, declare media types, byte limits, shapes, hashes, and artifact mappings.
Register only relative outputs created beneath the attempt output directory.

Use `context.infer("<alias>", inputs)` from custom C++ workflows. Copy any
needed output values into owned storage before the returned inference result is
destroyed. Never add a runtime dynamic plugin loader or an automatic backend
fallback.

## 4. Scaffold and implement

Install the application CLI from the repository checkout when needed:

```bash
python3 -m pip install -e ./application-cli
export PNMS_REPOSITORY="$PWD"
```

Create user applications outside the source checkout so image packaging starts
from a clean repository. Repository-owned examples may live under `plugins/`
when that is the established convention.

For Python:

```bash
pnms init <application-name> --runtime python --pipeline <profile>
```

Implement `plugin.yaml`, `workflow.py`, examples, tests, and the README. Existing
Python plugins do not require migration or a `pnms.yaml`. Use
`scripts/plugin_dev.py init` only when advanced phase-runtime or executor
scaffolding is required and unavailable through `pnms`.

For native:

```bash
pnms init <application-name> --runtime cpp \
  --backend <aoti|tensorrt> \
  --template <tensor|custom>
```

Use `--model-project /path/to/model/model-build.json` to adopt an existing Model
Builder project without rewriting its source or lock. Replace the generated
affine model, schemas, examples, model self-tests, workflow fixtures, and
qualification cases together. A native application normally contains
`pnms.yaml`, `plugin.yaml`, schemas, examples, fixtures, a Model Builder project,
and—when using `custom`—`native/workflow.cpp` and `native/CMakeLists.txt`.
Ensure the referenced Model Builder project is a durable source for the
application. Treat paths under QA, test fixtures, temporary directories, or
another application's private files as non-durable unless the user explicitly
requires that dependency. Record model and checkpoint provenance, but do not
copy or commit weights unless repository policy and licensing permit it.

Add the repository's canonical SPDX header to generated Python, YAML, C++, and
CMake files, using the language's comment syntax. For Python and YAML:

```text
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
```

For C++ and CMake, copy the canonical header and comment style from a neighboring
file of the same type. Do not add comment headers to JSON files. For Markdown,
follow neighboring repository documentation conventions rather than adding an
SPDX header merely because an HTML comment is possible. Follow an existing
neighboring file if the repository's canonical copyright text or license
changes.

For Python, keep manifest metadata, workflow ID, runtime classes, pipeline
profile, and any justified resource overrides consistent. Prefer schemas derived
from typed models for normal JSON plugins. Register files and datasets with
`ctx.outputs.create(...)` or `ctx.outputs.register(...)`; return only the
declared payload from `run()`.

Creating a file does not make it part of the public artifact contract. Register
only artifacts intended by the established contract, with deliberate names,
media types, primary designation, result payload, and response envelope. Do not
expose metadata, plots, or other incidental files as named artifacts without
confirming that they are intended outputs.

Add focused tests when the plugin contains nontrivial preprocessing, batching,
fanout, lifecycle, or output-registration behavior. Mock model loading in
CPU-only contract tests where practical, but do not replace required GPU
validation with mocks.

For native applications, add CPU contract tests for schemas, adapters, fixtures,
path safety, and failure behavior. Keep model compilation, direct native
inference, startup self-tests, and HTTP qualification as separate GPU evidence.

## 5. Validate in a repair loop

Use `pnms check --config-only` first. It validates the application contract
without claiming model execution coverage. Fix each failure before moving to a
more expensive stage.

### Validate Python applications

Select an interpreter containing the plugin's pinned framework, model-extra,
data-source, and hardware dependencies. A repository tooling environment is not
enough when it lacks runtime imports. Contract checks may run without a GPU when
the dependency set supports the local platform and does not initialize GPU-only
code. Launch `pnms` from that environment or set `build.python` in the optional
application descriptor; `--python` can override it for `check` and `build`.
Before phase execution, import the declared readiness modules with that
interpreter. For Earth2 workflows, also verify the selected Zarr backend. The
default Rust backend requires the `e2s_zarr_io` extension; select
`PHYSICSNEMO_SERVE_E2S_ZARR_BACKEND=python` only when the application supports
the Python backend, and report that Rust-backend coverage remains unverified.

```bash
export PLUGIN_PYTHON=/path/to/runtime/bin/python
export REQUEST=examples/request.json  # Use the application's actual fixture path.
pnms check --config-only --python "$PLUGIN_PYTHON"
pnms check --through-phase prepare --python "$PLUGIN_PYTHON"
pnms run --dev --input "$REQUEST"
pnms build --python "$PLUGIN_PYTHON"
pnms run --input "$REQUEST"
```

Run `pnms serve --dev` when the workflow requires the full scheduler pipeline
or when HTTP behavior must be verified. Confirm discovery, schema, readiness,
submission, status, results, and primary artifact retrieval. Direct runs do not
cover fanout, enabled batching, publication, or all postprocess result operations.

Before the runtime is available, Python syntax, JSON syntax, lint, and
`git diff --check` are useful but do not replace application or model validation.

### Validate native applications

Static native project checks require neither CUDA nor model execution:

```bash
pnms check --config-only
```

Build and execute on a compatible Linux GPU node with the selected Python export
environment, CUDA toolkit, CMake, C++20 compiler, backend SDK, and assigned GPU:

```bash
export REQUEST=examples/request.json  # Use the application's actual fixture path.
pnms build --environment local
pnms run --input "$REQUEST"
pnms serve --dev --port 8080
```

Use `--gpu <logical-index>` when several assigned GPUs are visible. A successful
native build must compile and numerically check the model, build the workflow
host, run independent startup and application fixtures, assemble a sealed
bundle, and record environment and source identities. Verify direct results and
artifacts before HTTP serving. Do not manually copy model artifacts between
build, bundle, and image stages.

If a release image is requested, use the documented `pnms build --image`
workflow with a compatible pinned base image. Packaging success is not GPU or
HTTP qualification. Test the exact immutable image identity before promotion;
keep credentials in the environment and forward only explicitly selected
variable names.

Run relevant repository tests for changed shared code. Run all H100 or
model-on-GPU tests only on the configured remote H100 host. If that host,
checkpoint, dependency, or credential is unavailable, report the exact
unverified step instead of claiming success.

When comparing an implementation with an existing application or contract,
classify each reported difference as:

- compatibility-preserving
- approved behavior change
- unapproved behavior change
- test/documentation-only

Also label the evidence for each relevant claim as locally validated, mock-only,
or requiring real runtime, GPU, or HTTP validation. Distinguish syntax, lint, and
static checks; `pnms check --config-only`; mocked unit tests; dependency and
import checks; real model execution; GPU or backend execution; numerical
comparison; HTTP/service qualification; and qualification of the exact release
image. Mocked tests do not establish real model or data-source integration,
network access, CUDA behavior, third-party cleanup, numerical parity, production
readiness, or HTTP behavior.

## 6. Completion criteria

Finish only when:

- the example request represents a realistic happy path
- input and output models match actual model behavior
- the Python or native architecture choice is justified from the complete
  workflow contract
- Python model loading and cleanup follow the intended process-cache lifecycle,
  or native model sessions and reusable state follow the resident-host lifecycle
- scheduling follows the runtime family's defaults unless a resource override
  is justified by calibrated or measured requirements
- framework, model-extra, data-source, and hardware dependencies are documented
- checkpoint provenance, access requirements, and license restrictions were
  reviewed
- generated Python, C++, CMake, and YAML files carry the canonical SPDX header
- named artifacts are registered and remain under the run directory
- native applications have explicit schemas, independent startup fixtures,
  risk-based qualification cases, no unused fixtures, sealed bundle evidence,
  a durable model-project source, and environment/source identity
- validation and available local tests pass
- validation evidence is labeled precisely without using mocked, local, build,
  packaging, GPU, or HTTP results to claim a stronger level of qualification
- required remote H100 validation passes or is clearly reported as pending
- the application README documents architecture, dependencies, model/checkpoint
  setup, example usage, outputs, validation scope, and known limitations

Summarize the selected architecture, files changed, checks run, and any
remaining deployment or GPU-validation requirements.
