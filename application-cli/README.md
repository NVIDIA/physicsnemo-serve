# PhysicsNeMo Serve application CLI

`pnms` provides one application workflow for Python plugins and compiled C++
workflows: initialize, check, build, run and serve. It composes the existing
Model Builder and serving code. Existing `plugin_dev.py`, `pnms-model-builder`
and C++ SDK commands retain their existing flags, defaults and formats.

The user workflow runs on your own machine or GPU cluster allocation. It does
not require Lepton. Our GPU acceptance and release QA use Lepton separately.

## Install from a Git checkout

For a Git-less source export, follow the setup under
[HTTP serving and release images](#http-serving-and-release-images).

From the repository root, with Python 3.11 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ./application-cli
cargo build --locked -p inference_server
export PNMS_REPOSITORY="$PWD"
pnms --help
```

Keep the checkout available: the frontend locates the existing developer tools,
Model Builder and C++ sources there. Set `PNMS_REPOSITORY` when using the installed
command from another directory. Request checks use the matching
`inference_server` executable offline. When set, `PNMS_SERVICE_BIN_DIR`
selects the directory containing that executable. Otherwise, PNMS searches
`PATH` first, then falls back to the checkout's Cargo build directories
(`target/debug` and `target/release` by default).
Alternatively, invoke the checkout directly:

```bash
python "$PNMS_REPOSITORY/pnms" --help
```

Create applications outside the source checkout so the checkout stays clean
for image packaging. The examples use this directory:

```bash
mkdir -p "$HOME/pnms-apps"
cd "$HOME/pnms-apps"
```

All commands produce JSON reports. Errors go to stderr; failed checks and runs
return a nonzero exit code. Use `pnms COMMAND --help` for that command's options.
Custom `--output` directories for `run` and `serve` must be outside the selected
build's sealed bundle or frozen Python plugin.
For native host serving, this also applies to `serve.artifact_root`.

## Python plugin development

Initialize and exercise a CPU Python example:

```bash
pnms init my-plugin --runtime python
cd my-plugin
printf '{"value": 7}\n' > examples/request.json
pnms check
pnms run --dev --input examples/request.json
pnms build
pnms run --input examples/request.json
```

The example returns `value: 7` and `doubled: 14`. Initialization creates the
existing `plugin.yaml`, `workflow.py`, `examples/` and plugin README. A Python
project does not need `pnms.yaml`. The default profile is `python-test` and the
default pipeline is `simple`; use `--pipeline postprocess`, `batch`, `ensemble`
or `prefetch` when initializing a different pipeline.

Existing plugins need no initialization or migration:

```bash
cd /path/to/existing-plugin
pnms check --config-only
pnms build
pnms run --input examples/request.json
```

`build` captures the plugin source and assets under a new `.pnms/builds/`
directory. Normal `run` uses the last successful snapshot and its recorded
Python interpreter. `run --dev` reads current source and does not require or
publish a build. Restart development execution after editing source; hot reload
is not provided.

Python snapshots exclude `.env` and `.env.*` files and directories at every
level, including case variants and Git-ignored paths. Supply credentials through
the runtime environment. Image serving forwards only explicitly selected exports:

```bash
export NGC_API_KEY
pnms serve --env NGC_API_KEY
```

Repeat `--env NAME` for each exported variable the application needs. Pass names
only; `NAME=value` assignments are rejected. Local Python `check`, `run`, and
`serve --dev` already inherit exported variables; `--env` is image-serving-only
and cannot be combined with `--dev`. Development commands retain the current
source files.
Existing snapshots containing dotenv paths must be rebuilt before use or image
packaging, including `--from-build`.

Custom runtime profiles and phase executors already declared in a plugin stay
authoritative. Advanced scaffolding options remain available through the
unchanged [plugin development CLI](../scripts/plugin_dev.py).

Use an existing environment with Python 3.11 or newer. PNMS uses the interpreter
that launched it unless you set `build.python` in this optional application
descriptor. For `check` and `build`, `--python /path/to/venv/bin/python`
overrides that selection.

```yaml
schema_version: 1
name: my-plugin
runtime: python
plugin: .
build:
  python: /path/to/venv/bin/python
```

Install the plugin's dependencies into that environment before running PNMS.
PNMS uses the HTTP server's Rust code to resolve the request ingress contract
and validate requests and authored examples. The selected Python interpreter
runs the workflow hooks.
Include referenced schemas in the supplied schema document for offline checks.
PNMS builds Python plugins locally from their source and selected environment.
The first successful build also generates `pnms.lock` for the selected
interpreter and installed distribution metadata. See
[environment locking](#environment-lock-and-repeat-builds).
Frozen local runs use the build's recorded interpreter and check its Python
major and minor version when the build recorded them.

### Python checks and local HTTP development

```bash
pnms check --config-only
pnms check --through-phase prepare
pnms run --dev --input examples/request.json
pnms serve --dev --port 8080
```

`check` reuses plugin validation, readiness and supported example hooks. Its
`coverage` records which hooks ran and which service stages were not exercised.
`needs_setup` with a preparation-only result is a partial check, not a full
successful run; the new CLI returns nonzero while the legacy command keeps its
existing exit behavior.

Direct execution supports ordinary Python hooks. Fanout, nonempty prefetch
plans, enabled batching, publication stages and postprocess result operations
require the service pipeline and produce an actionable error. A prepare-only
check can still inspect those plans.

Direct results include files registered during execute and postprocess along
with explicitly returned artifacts. A postprocess artifact with the same name
and storage path overrides the fields it supplies.

Python `run` uses the plugin's default request content type. Select another
content type admitted by the manifest with `--content-type application/json`
or `--content-type multipart/form-data`. Multipart input uses a JSON file with
`form_fields` and `files` objects. To supply a media type for a file listed
in `files`, add `--input-file-media-type values=application/x-tensor` to
`pnms run`. The plugin manifest must admit that type.
`check` and `run` resolve authored example uploads from the plugin root first,
then from the fixture JSON directory. Frozen runs use the built plugin for the
plugin-root lookup. Other requests look beside the request JSON first. Example
validation uses the first declared media type when the filename does not
indicate an allowed type.

`serve --dev` uses the existing local server/worker topology and source checks.
In PNMS-managed Python `plugin.yaml` files, spell out fields that would be
inherited through a YAML merge key (`<<`). PNMS checks this before using the
manifest for development, builds, or release startup.
For explicit Python stages, use queue names without surrounding whitespace and
quote names that YAML would interpret as numbers, booleans, or date-time
values. A plain ISO date such as `2026-12-06` can be used as written. Each
worker role needs its own queues, separate from the execute and dead-letter
streams. Direct CPU execute stages use an enabled executor queue such as
`execute.python.test`.
Repeated stages of the same role may share a queue, and all schedule stages
use one work queue. Scheduled routes require an enabled GPU executor. The
results worker listens on each authored `persist_results` queue and on
`results`, where Python execute workers can publish completions.

The Python host and workers use the selected environment. Foreground progress
goes to stderr, and on normal exit the final report goes to stdout as JSON.
It needs Redis, Rust service binaries or Cargo, and the existing Python worker
bindings. Follow the [plugin authoring guide](../docs/plugin-authoring-guide.md)
for those one-time prerequisites; the unchanged `plugin_dev.py bootstrap-python`
command can prepare its existing bindings. `--skip-build` uses already-built
service binaries. If you set `PNMS_SERVICE_BIN_DIR` for `--skip-build`, provide
the server and all required workers in that directory. Development HTTP serving
does not need a release image or Docker.

## Native build and inference on a GPU node

Use Linux x86_64 with a compatible NVIDIA driver, `nvidia-smi` on `PATH`,
a CUDA development toolkit including `nvcc`, CMake and a C++20 compiler.
A Python venv supplies the Python dependencies. Install the driver and native
compiler toolchain on the GPU node.
Select the GPU assigned to you by the cluster scheduler. If the scheduler has
already set `CUDA_VISIBLE_DEVICES`, retain that allocation.

For an existing venv, install compatible model/export dependencies from the
source checkout, then initialize and build the included affine example:

```bash
python -m pip install "$PNMS_REPOSITORY/native-inference/model-builder[export]"
cd "$HOME/pnms-apps"
pnms init my-native --runtime cpp --backend aoti
cd my-native
pnms check --config-only
pnms build --environment local
pnms run --input examples/request.json
```

The generated model computes `values * 2 + 1`. Its two independent workflow
fixtures and model self-test fixtures are included. For the default input
`[0, 1, -1, 4]`, the result is `[1, 3, -1, 9]`.

`pnms` builds the inference SDK in the build attempt directory when no installed
SDK is selected. Model Builder compiles and checks the model. PNMS builds the
shared workflow host and verifies independent application fixtures before
publishing the build. Local build and direct inference use the prebuilt Rust
validator offline, alongside the native toolchain and the selected Python venv.

Existing tensor/custom native plugins retain their authored pipeline and may use
a custom schedule queue. The native worker requires the terminal results stage
to keep both id and queue `results`, with `next: null`. Schedule queues cannot use
the internal streams `release`, `results`, or `dlq`, or end in the reserved
consumer-group suffix `:grp`. `pnms` rejects unsupported pipelines before
compilation and leaves the authored files and last successful build intact.

If several allocated GPUs are visible, select one at build time:

```bash
pnms build --environment local --gpu 0
```

The numeric selector is a logical index within the current allocation. The
build records the selected GPU product/architecture and runtime stack; a
different GPU or incompatible runtime stack does not reuse an unrelated cached
compiled model. Runtime admission checks the actual serving device.

### Existing or managed environments

This minimal native descriptor is generated by initialization:

```yaml
schema_version: 1
name: my-native
runtime: cpp
models:
  primary:
    project: model/model-build.json
build:
  backend: aoti
  environment: local
  target: current-gpu
workflow:
  template: tensor
serve:
  port: 8080
```

Create a venv with the model's export dependencies and select its interpreter
with `--python` or `build.python`. PNMS probes that interpreter and the native
toolchain and reports missing dependencies or differences from the recorded
environment. To use an existing C++ SDK, set `build.sdk_prefix` to the installed
prefix containing its headers, libraries, and CMake package. Set
`build.runtime` if you need to select a separate `physicsnemo-infer` executable.

For explicit environment provisioning, set `build.venv` to a path such as
`.pnms/env`. PNMS delegates creation of a missing environment to Model Builder.
Optional `build.requirements` lists requirements files relative to the
application root. For an incompatible environment, select or provision one
with the versions required by the model.

For TensorRT, initialize with `--backend tensorrt`, install compatible TensorRT
Python/export dependencies, and supply the full TensorRT C++ SDK through
`build.tensorrt_root`. A pip package alone does not replace the native SDK.
`build.tensorrt_cuda_major` selects the SDK CUDA major when creating a managed
environment. See the [Model Builder setup guide](../native-inference/docs/user-guide.md).

### Your model and custom C++ workflow

To adopt an existing Model Builder project:

```bash
cd "$HOME/pnms-apps"
pnms init my-serving-app --runtime cpp \
  --model-project /path/to/model/model-build.json
```

The application references the project; it does not rewrite the original
project or its lock. Replace the generated affine request, workflow cases and
model self-tests with independent expectations for your own model before
building. Update its model adapter, weights and representative tensor cases as
described in the [Model Builder guide](../native-inference/docs/user-guide.md).

The tensor template maps JSON fields to compiled tensors without user C++.
For custom preprocessing/postprocessing, use:

```bash
cd "$HOME/pnms-apps"
pnms init custom-native --runtime cpp --template custom --backend aoti
```

This also creates `native/workflow.cpp` and `native/CMakeLists.txt`. Edit the
generated workflow implementation, which calls `context.infer("primary", ...)`,
then run the same `check`, `build` and `run` commands. C++ source changes require
a build before execution.

### Raw tensor file inputs

The tensor workflow also accepts little-endian FP32 files. For the generated
four-element affine model, set these fields in `pnms.yaml`:

```yaml
workflow:
  template: tensor
  tensor_adapter:
    model_alias: primary
    inputs:
      input: {request_field: values, codec: raw-fp32-le}
    outputs:
      output: {response_field: values, codec: json-array-fp32}
ingress:
  content_type: multipart/form-data
  files:
    - name: features
      required: true
      media_types: [application/octet-stream]
      max_size_mb: 1
```

Use the following `request.json`, with shape and byte size matching your tensor:

```json
{"values":{"artifact":"features","dtype":"float32","shape":[4],"byte_order":"little","layout":"contiguous","size_bytes":16}}
```

Each independent case in `fixtures/cases.json` uses the same request descriptor
and an `inputs` mapping such as `{"features":"fixtures/input.f32"}`, alongside
its expected output. Build captures those fixture bytes inside the sealed bundle;
fixture paths are relative to the application root. Declared file limits and
media types apply to fixture checks and inference.

```bash
pnms build my-app
pnms run my-app --input request.json --input-file features=input.f32
pnms serve my-app --dev
```

By default, `run` infers each file's media type from its extension and falls
back to `application/octet-stream`. Use `--input-file-media-type` when the
manifest admits a custom type for the file alias.

```bash
pnms run my-app --input request.json --input-file features=input.f32 \
  --input-file-media-type features=application/x-tensor
```

For HTTP, send the descriptor as the `values` form field and upload its file:

```bash
curl -F 'values={"artifact":"features","dtype":"float32","shape":[4],"byte_order":"little","layout":"contiguous","size_bytes":16}' \
  -F 'features=@input.f32;type=application/octet-stream' \
  http://127.0.0.1:8080/v1/infer/my-app/run
```

### Build outputs and direct SDK use

The specialized [CFD application guide](../docs/cfd-native-workflow-and-benchmark.md)
shows how to adopt verified Transolver full/tail packages through the same
build/run/serve commands and compare the Python, AOTI and TensorRT workflows.

A successful native build's JSON report includes:

- `models.<alias>.package`: the complete compiled model package for existing C++
  SDK consumers, with `model.json` and the selected backend's artifacts;
- `bundle`: the relocatable application containing the same model bytes and
  compiled shared workflow;
- `bundle_digest`, environment identity, validation evidence and stage results;
- `environment_lock.digest` and `environment_lock.snapshot`: the generated
  application stack lock identity and its complete snapshot for this build.

Those paths are relative to the report's `root`. AOTI packages contain
`model.pt2`; TensorRT packages contain `model.plan`. Keep each complete package,
including its manifest and dependencies. There is no separate model-only build
target or extraction step. The existing [C++ SDK](../native-inference/cpp-runtime/README.md)
can consume the compiled model package directly.

The shared workflow and direct runner are installed under
`bundle/workflow/lib/` and `bundle/workflow/bin/`. `pnms run` resolves the bundle
automatically; it does not copy model artifacts by hand or need a service stack.
Use `pnms run my-app --input request.json --operation refine` to select a
supported native operation. Omitting `--operation` uses the sealed bundle's
default for both local and container execution.

For shared native workflows, the run report's `output_dir` points to the
attempt's `artifacts/` directory. Resolve the result's relative artifact paths
against that directory. Read the result report at `result.json` in the attempt
directory. The `startup_path` and `log` fields point to files under `.pnms-run/`.

### Environment lock and repeat builds

The native build probes the selected Python interpreter, including a venv
chosen with `--python` or `build.python`. Its receipt records the installed
distribution versions, relevant Torch/TensorRT file fingerprints, native
compiler/SDK/runtime identity, linked provider library hashes and selected GPU
product/architecture. Replacing relevant dependency bytes can invalidate reuse
even when the advertised package version is unchanged. A venv does not isolate
the GPU driver, CUDA toolkit or system libraries; those must also be compatible.

The first successful `pnms build` creates `pnms.lock` in the application root.
Each build receipt retains its lock digest and complete snapshot, so later lock
refreshes do not rewrite earlier receipts. Initialization and checks do not
create the application lock. You can commit the generated lock with your
application source.

Subsequent builds compare the selected environment with this lock. Native locks
record backend, C++ ABI, dependency/provider fingerprints, SDK/runtime bytes,
toolchain versions and GPU product, SM architecture, MIG mode and driver.
Explicit container builds also record the pinned outer `build.builder_image`
reference, even though Builder runs in local mode inside that image. Installation
paths and GPU UUIDs are excluded. Model source, weights, custom workflow source,
fixtures and HTTP contracts are excluded, so ordinary application edits do not
require a lock refresh when the selected environment stays the same.

The selected Python environment must use non-editable dependencies for model
cache reuse. PNMS recompiles models when it detects an editable install.

For Python plugins, the lock records only the selected interpreter's version,
implementation/platform and distribution versions/metadata identities. This
works with the existing `--python` or `build.python` venv selection and adds no
Torch, CUDA, GPU, native SDK or Docker requirement.

On drift, the diagnostic identifies differing fields, such as `native.gpu.name`
when selecting another GPU product, and asks you to restore the locked
environment or explicitly accept the new stack:

```bash
pnms build --refresh-lock
# Optional: pnms build --refresh-lock --image my-application:0.2
```

Observed dependency/GPU drift is rejected before SDK creation; the complete
installed SDK/provider identity is checked before model compilation. Refresh
replaces the lock only after the complete requested build, fixture checks and
optional image packaging succeed. A failed refresh preserves the prior lock,
last successful build and last successful image selection. Concurrent publication
is serialized so a stale failed attempt cannot roll back a completed build.
`--from-build` consumes its completed receipt without refreshing the lock and
cannot be combined with `--refresh-lock`.

This is a generated **observed environment lock**, not a dependency installer or
a complete reproducible-environment specification. It does not install a locked
Python environment or hash every arbitrary package file. Existing Model Builder
locks remain independent and authoritative for their own projects; application
builds use captured copies without rewriting the original model project or lock.

### Native SDK builds and model reuse

Without `build.sdk_prefix`, PNMS configures, compiles, and installs the native
SDK in a fresh attempt directory. For repeat builds, provide a stable, compatible
installed SDK with `build.sdk_prefix`. This also keeps the SDK loader path
stable, which helps match the recorded export environment for model reuse.
When switching a locked application to an installed SDK, use
`pnms build --sdk-prefix /path/to/sdk --refresh-lock` to record the change
after a successful build.

PNMS can reuse sealed and verified model outputs when their inputs, selected
runtime stack, and export environment match. Every application build still
compiles and installs its workflow host in a private attempt directory. The
receipt records that attempt's CMake log and compatibility information. PNMS
then assembles a bundle and checks its fixtures against the selected models.

List additional project files or directories used by custom build recipes under
`workflow.dependencies`. Paths are resolved relative to the application root
and checked before CMake runs. CMake code still controls how it reads those inputs
and when it generates files.

```yaml
workflow:
  template: custom
  source_dir: native
  target: my_workflow
  dependencies:
    - shared/include
    - codegen/schema.json
```

Normal `run` and `serve` consume completed outputs. The repository's
[acceptance workflow](../qa/native_inference/PNMS.md) verifies model cache reuse
and fresh workflow compilation on repeat builds and lock refresh.

## Optional native container compilation

Use project-relative paths or explicit absolute paths for model inputs in
container builds. The host and the builder image may use different home
directories.

Set `build.builder_image` to your immutable compiler/SDK image reference, such
as `your-registry/compiler@sha256:<64-hex-digest>`. It must contain the selected
framework, model dependencies, compatible native toolchain/SDK and application
CLI Python dependencies. Put the matching Linux `inference_server` executable on
the builder image's `PATH`.
Container checks and builds use Python and the SDK provided by that image.
If the image installs its SDK at a different path, set `build.container_sdk_prefix`.
Use `--environment local` to select an interpreter with `--python` or an
installed SDK with `--sdk-prefix`.

```bash
pnms build --environment container
pnms run --input examples/request.json
```

The outer container sees only the selected allocated GPU. `pnms` invokes the
Builder in local mode inside it, then captures the workflow and
models together. Subsequent direct execution follows the recorded container
environment. Docker is required for this explicitly selected path. Local mode
does not silently fall back to Docker. Source paths through symlinks outside the
application and repository mounts must use their resolved paths instead.

The build receipt records the outer Docker GPU separately from CUDA device 0
inside the container. Direct runs and image serving use that recorded device by
default and check it against the current allocation. Use `--gpu` to select a
different allocated device.

With a numeric `CUDA_VISIBLE_DEVICES` allocation, `pnms` uses the local NVIDIA
driver and the current CUDA device order to resolve the GPU's UUID before
launching Docker. For a remote Docker daemon with no NVIDIA driver on the
client, supply a single allocated GPU UUID in `CUDA_VISIBLE_DEVICES`.

Python source packaging uses its local venv. Use `--image` for Python Docker
release packaging; `--environment container` selects native compilation only.

## HTTP serving and release images

For native host HTTP development after a successful local build:

```bash
pnms serve --dev --port 8080
```

This prepares disposable workspace configuration and starts owned Redis,
scheduler, results, native worker and HTTP server processes. It uses the
compiled bundle, exposes native readiness, and cleans up its own processes on
shutdown. First-time host serving needs Cargo and Redis; it does not need
Docker. CPU-only image assembly and GPU compilation are separate stages.

Creating a release image requires Docker/BuildKit. Add a pinned `serve.image`
reference to `pnms.yaml` before packaging:

```yaml
serve:
  port: 8080
  image: your-registry/runtime@sha256:<64-hex-digest>
```

For native workflows, choose a runtime image matching the selected Python,
Torch/CUDA or TensorRT stack and C++ ABI. Packaging checks compatibility and
fails on a mismatch; it does not silently recompile the model for another
stack. For Python plugins, the base must be a complete existing PhysicsNeMo
Serve Python server/worker image, with its entrypoint, binaries and the plugin's
dependencies. An arbitrary CUDA or PyTorch base is insufficient. Use a base
built with a worker that supports PNMS worker protocol 1, which covers
execute-stage completion and reservation handling. Packaging checks that
protocol before assembling the image.

```bash
pnms build --image my-application:0.1
pnms serve --port 8080
```

Python release images with a GPU primary executor need a scheduler to route
requests to per-device worker queues. Use a scheduled `pipeline.profile` such
as `batch`, or place a stage with `phase: schedule` and `handler: schedule`
immediately before execution in an explicit `pipeline.stages` list. All
schedule stages must share one work queue, and `release` is reserved for
scheduler completions. Declare logical queue names such as `prepare` in
`plugin.yaml` without the base image's Redis stream prefix, such as
`physicsnemo:`. Packaging adds the prefix and checks the route using the base
image's prefetch and output publication settings.

Python release images route compact CPU `postprocess` and `prefetch` profiles
directly to the CPU worker. The image keeps the authored manifest for inventory
verification and gives the server a manifest with the direct stages.
For custom routing, declare the stages in `pipeline.stages`. Every scheduled
route requires an enabled GPU worker pool in the packaged runtime. Use a GPU
resource profile in `resources.defaults` or have `prepare()` select an enabled
GPU executor and request at least one GPU.

For a Python image with a GPU primary executor, `pnms serve` selects one GPU
using the current allocation. Pass `--gpu INDEX_OR_UUID` when you need to pick a
device. If a CPU-primary image retains an alternate GPU executor for scheduled
requests, pass `--gpu INDEX_OR_UUID` to start that worker alongside the CPU
worker. Indices are relative to `CUDA_VISIBLE_DEVICES` when set. Rebuild older
CPU-primary images with `pnms build --image` to record their GPU executor metadata.

For Python and native images, add repeatable `--env NAME` selections to forward
exported host variables. Unselected host variables are not forwarded. Names must
be portable environment identifiers, and missing exports fail before launch;
exported empty values are allowed. Duplicate names are forwarded once, in the
selected order. The launcher reserves its identity, GPU, port, topology, and
runtime path settings, including the `PNMS_`, `NATIVE_`, and
`PHYSICSNEMO_SERVE_` namespaces. Docker inherits each selected value from the host;
PNMS records only its name in command arguments and `launch.json`. Docker's
container environment and application output may still contain the value.

The image includes the compiled models and shared C++ workflow for a native
application. They reside under `/opt/physicsnemo-release/models/` and
`/opt/physicsnemo-release/workflow/`. Python images retain their Python source
and runtime through the existing serving image. `serve` selects the immutable
local image ID rather than relying on a mutable tag. Publishing is explicit:

```bash
pnms build --image your-registry/my-application:0.1 --push
```

Publishing uses a unique staging tag in the destination repository. `pnms`
verifies the staged manifest and promotes its digest to the requested tag.
Registry credentials need permission to write both tags. The staging tag
remains in the registry.

An existing completed build can be packaged on a separate Docker host with
access to the copied build directory and the matching source checkout. Run
the command from any working directory and point `--repository` or
`PNMS_REPOSITORY` at that checkout.

```bash
pnms build --from-build /shared/application-build/build.json \
  --repository /src/physicsnemo-serve --image my-application:0.1
```

The receipt supplies the captured base image and identifies the sealed native
bundle or frozen Python plugin. Build from a clean source checkout for image
packaging. Dirty or unverified source can still produce a local build. Rebuild
from clean source to package that build or a receipt that predates producer
source verification. Keep the producer checkout unchanged throughout the build.

Both the build checkout and the checkout used for detached packaging must
preserve committed file bytes, including line endings. Git can report a clean
checkout even when it converts LF to CRLF. Run `git ls-files --eol` to check for
differences such as `i/lf w/crlf`. If Git converted line endings, create a fresh
clone with `git clone -c core.autocrlf=false <repository-url> <checkout>` and
check out the required revision there.

Set `serve.image` to an immutable digest before building for detached packaging.
Packaging checks the exact checkout revision against the receipt and freezes
its verified tracked packaging inputs into a private Docker context. Native
images compile the server from that source. Python images copy the verified
release helper and use the server from the pinned base.

For image packaging from a Git-less source export, keep the exported tree
unchanged. Use a Git checkout for editable installation, which writes
`.egg-info` metadata into the source tree. Activate a Python environment
outside the export, install the CLI dependencies into that environment,
and use the export's launcher for build and packaging commands.

```bash
python -m pip install 'pyyaml>=6' 'jsonschema[format-nongpl]>=4.26' 'redis>=5'
export PNMS_SERVICE_BIN_DIR=/path/to/matching/service/bin
python /path/to/export/pnms --help
```

Set `PNMS_SOURCE_SHA` to the full revision and
`PNMS_SOURCE_METADATA=/path/to/source.json` at build time. Keep the original
trusted clean-source capture receipt and its adjacent `source-inventory.json`
outside the export, as produced by `scripts/prepare_pnms_qa_context.py`. The
receipt must contain the matching `source_sha`, `source_dirty: false`, and
`source_inventory_sha256`. Use the same metadata when packaging from that
export. The CLI verifies the inventory digest, file SHA256, size and file mode
where supported.

The CLI passes the sealed compiled bundle into image assembly automatically;
there is no manual model-to-image copy step. No GPU is needed for image assembly.
Packaging records GPU startup/HTTP checks as not run; successful image assembly
does not by itself qualify a release.

Repository QA exercises this same public packaging command and qualifies the
published immutable image separately. These tests belong to our CI infrastructure;
they do not add cloud tools or accounts to the application commands. See the
[QA profile guide](../qa/native_inference/PNMS.md) for the tested paths.

Repository automation also connects GPU compilation, verified build handoff,
CPU image packaging, and immutable-image Lepton acceptance for AOTI and
TensorRT. The [automatic release qualification guide](../qa/native_inference/PNMS.md#automatic-native-release-qualification)
describes its approval policy and CI configuration. This automation uses the
same public build and packaging commands shown above.

The HTTP API keeps its existing asynchronous contract. For the native example:

```bash
curl --fail-with-body http://127.0.0.1:8080/readyz
curl --fail-with-body http://127.0.0.1:8080/v1/infer/my-native/run \
  -H 'Content-Type: application/json' \
  -d '{"parameters":{"values":[0,1,-1,4]}}'
# Poll /v1/infer/my-native/<returned-run-id>/status and /results.
```

## Diagnostics and verification scope

Build, model checks and run results keep structured reports and logs beneath
`.pnms/`. Failed attempts preserve evidence and do not replace the last
successful build. A Python check reports actual phase coverage; a native build
retains delegated Model Builder output and numerical-check evidence. Inspect
the specific reported log when configuration, compilation, native loading or
numerical verification fails.

CPU component tests cover the public Python CLI, artifact dispatch, native
configuration, installed workflow runner and owned lifecycle cleanup. They are
separate from GPU and HTTP acceptance, which run through repository QA on Lepton.
The [QA profile guide](../qa/native_inference/PNMS.md) describes those profiles
and the boundary between component checks and release-image qualification.

## Workflow and platform boundaries

```mermaid
flowchart LR
    Init["pnms init: Python or C++"] --> Check["pnms check"]
    Check --> Build["pnms build"]
    Build --> Snapshot["Verified application build"]
    Snapshot --> Run["pnms run: local inference"]
    Snapshot --> Dev["pnms serve --dev: host HTTP"]
    Snapshot --> Image["pnms build --image: Docker packaging"]
    Image --> Serve["pnms serve: built image"]
```

Python development and snapshots use the selected Python environment. Native
model and workflow compilation target Linux x86_64 GPU nodes with the required
CUDA/C++ toolchain. Windows CPU checks cover Python development, native project
creation and planning, and the portable installed SDK/workflow components;
Windows native GPU serving is outside this release's supported scope.

Docker is required for release-image assembly and image launch, and when explicitly
selecting container compilation. Local native builds and direct inference use a
Python venv and the system CUDA/C++ toolchain. Existing standalone Model Builder,
SDK and plugin development commands remain available.
