# Aurora 1.5 ensemble service and parity QA

The opt-in QA test submits the real `e2s-aurora1p5-ensemble` plugin through the
PhysicsNeMo Serve HTTP API and downloads its forecast artifact. It checks the
decoded Zarr data: all coordinates, requested fields, hourly cadence, unchanged
initial conditions across members, diagnostic NaNs at initialization, finite
predictions, and distinct ensemble forecasts. Its default two-member,
12-hour request exercises multiple batches and crosses the six-hour
autoregressive boundary.

Run GPU inference and parity on the configured remote H100 host. Local tests
of the validator do not establish real-model compatibility or numerical parity.

The 2026-11-17 H100 validation used a frozen 2025-01-01 initialization, two
members, batch size one, 12 hourly steps, and `t2m`, `msl`, `z500`, and `tp1h`.
Both SDK execution and the full HTTP workflow with the Rust Zarr backend
matched the standalone Earth2Studio Python-backend reference exactly: all five
coordinates matched and every tested field had maximum absolute difference
`0.0`. A warm SDK repeat after an intervening changed-seed request also matched
exactly. These results cover that request and the recorded runtime versions.

## Managed Lepton endpoint E2E

Use the `aurora_e2e` suite to deploy a published candidate image to the
configured Lepton QA workspace. The runner enables the Aurora plugin, waits
for its endpoint URL to report healthy, and runs pytest with the endpoint
bearer token. The test submits one forecast, polls it to completion, downloads
the Zarr result, and validates the data and GPU execution metadata. The runner
attempts to remove the endpoint after the test, including after a failure.
A deployment removal error fails the managed suite.

In GitHub Actions, select **Lepton QA**, choose `aurora_e2e`, and provide the
published `image_tag`. From a checkout configured with the Lepton CLI and
workspace credentials, the equivalent command is:

```bash
uv run --extra qa python -u qa/scripts/run_qa.py \
  --service rust --suite aurora_e2e --image-tag "$CANDIDATE_IMAGE"
```

The suite is opt-in and uses the configured Lepton GPU shape, which defaults
to one H100. The runner collects endpoint logs, JUnit results, and forecast
evidence under the repository's `artifacts/` directory by default. GitHub
Actions retains the logs, JUnit results, and forecast JSON evidence.

## E2E against an existing endpoint

Start the service using the repository's normal deployment procedure with this
plugin enabled. The image provides the shared Earth2Studio runtime at
`/opt/physicsnemo-serve-venv/bin/python` (Earth2Studio 0.20.0 and Microsoft Aurora
2.0.1). The plugin uses the existing `earth2-cpu` and `earth2-gpu` executor
classes. The default source is historical ARCO ERA5. Supply the existing
QA authentication token through `LEPTON_ENDPOINT_TOKEN`. The shared QA harness
requires a nonempty token even for an unauthenticated local service; use
`LEPTON_ENDPOINT_TOKEN=local-test` only for that case. Use a valid endpoint
token for authenticated deployments.

Set `AURORA_ENDPOINT_URL` to the service URL and run:

```bash
QA_AURORA_E2E_ENABLED=1 \
QA_AURORA_E2E_ARTIFACT_DIR=/tmp/aurora-evidence \
uv run --extra qa pytest -q qa/inference/test_aurora1p5_ensemble_e2e.py \
  --service rust --urls "$AURORA_ENDPOINT_URL"
```

Set `QA_AURORA_E2E_REQUEST_PATH` to use another request JSON. The E2E request must
contain one forecast initialization, at least two members, at least seven
steps, `t2m`, and an output-only diagnostic (or all variables). Set
`QA_AURORA_E2E_TIMEOUT_SECS` to change the default 7,200-second execution deadline.

The test uses a separate HTTP session without retries for its single submission;
a lost POST response fails the test instead of launching another GPU job.
Read-only status/results requests use the existing QA HTTP adapter. The archive
download uses a separate authenticated session without response hooks so the
shared client's JSON/text logger cannot buffer the entire Zarr ZIP. Evidence
contains the request, submission, latest status, result envelope, downloaded
Zarr archive, model metadata, and decoded-data validation summary. Without a
reference, the summary explicitly records `parity: not_requested`.

## On-demand input acceptance

Configure an operational deployment as described in the
[Aurora plugin guide](../plugins/e2s-aurora1p5-ensemble/README.md#on-demand-operational-snapshots).
For the first request, use a fresh snapshot root with two available,
complete analysis deliveries for a six-hour cycle. Run the existing
endpoint test with `QA_AURORA_E2E_EXPECT_OPERATIONAL=1` and a request for
that cycle in `QA_AURORA_E2E_REQUEST_PATH`. This also checks the snapshot
hash and both source-analysis hashes and validity times. Synthetic
analyses can qualify the request, builder, and inference path. Qualification
of an operational provider requires its actual delivered analyses.

The CPU REST test drives the real prepare, prefetch, and results roles with
two snapshot builders running separately. It checks that an independent
cycle reaches scheduling while a slow acquisition exceeds the prepare
timeout. Once the slow snapshot is ready, the original run reaches
scheduling with the same run ID. An unavailable cycle fails before
scheduling.

```bash
QA_AURORA_OPERATIONAL_REST_ENABLED=1 \
uv run --extra qa pytest -q tests/test_aurora_operational_rest_e2e.py
```

For ECMWF GRIB qualification, set `QA_AURORA_E2E_EXPECT_GRIB=1`. The test
requires the native GRIB recipe and verifies the digest of each delivered
file. Use a fresh snapshot root for a cold deployment test. Keep the
published snapshot available after teardown so the standalone reference can
consume the exact file identified by the endpoint's input SHA256. Synthetic
GRIB can qualify the decoding and serving path. Live qualification uses
recent analyses from the configured delivery.

## Numerical parity against standalone Earth2Studio

Use an immutable input snapshot for both runs. Matching dates and a live data
source are insufficient evidence that both executions read identical bytes.
The standalone runner imports Earth2Studio directly; it never invokes the
PhysicsNeMo Serve plugin for its baseline.

Run the reference in the same Python/CUDA environment and on the same GPU type
as the service worker, using its shared Earth2Studio interpreter. When using
the image, run this command inside a test container with the repository checkout
available as its working directory and a persistent directory for inputs and
reference outputs (replace `/tmp` below if it is ephemeral). Install the QA runner dependencies in that runtime
(`pytest`, `requests`, and `dask[array]`) if absent. With the default request:

```bash
/opt/physicsnemo-serve-venv/bin/python qa/scripts/run_aurora1p5_reference.py \
  --request plugins/e2s-aurora1p5-ensemble/examples/default_request.json \
  --input-file /tmp/aurora-inputs.nc --capture-inputs \
  --output /tmp/aurora-reference.zarr --device cuda:0
```

`--capture-inputs` fetches all 83 Aurora input variables from ARCO ERA5 for the
requested initialization and its six-hour history. It writes a NetCDF
DataArray with `time, variable, lat, lon` dimensions. Omit `--capture-inputs`
when consuming an existing snapshot. Both the service and reference accept
these four dimensions in any order. Use `--capture-inputs --capture-only`
without `--output` to capture inputs without running the reference forecast.
Existing snapshots and output stores are not overwritten.

Generate the reference before starting or warming the service GPU worker. Run
the two model processes sequentially so they do not compete for H100 memory.

The reference writes `/tmp/aurora-reference.zarr.reference.json` containing the
effective request, input-file SHA256, checkpoint identifier/package revision,
package versions, CUDA version, and GPU name. Keep it alongside the reference.

Configure the service worker **before startup** with:

```bash
export PHYSICSNEMO_SERVE_AURORA_INPUT_FILE=/tmp/aurora-inputs.nc
```

The file must be available at that path inside the worker's runtime/container;
the QA client and reference runner may use a different path to identical bytes.
Use a read-only mount and restart workers when changing the configured file.
This is deployment configuration, not a client-controlled path in the request.

Then run:

```bash
QA_AURORA_E2E_ENABLED=1 \
QA_AURORA_REFERENCE_ZARR=/tmp/aurora-reference.zarr \
QA_AURORA_E2E_ARTIFACT_DIR=/tmp/aurora-parity-evidence \
python -m pytest -q qa/inference/test_aurora1p5_ensemble_e2e.py \
  --service rust --urls http://127.0.0.1:8000
```

The reference sidecar supplies the request unless an explicit request file is
set. Before comparing predictions, the test requires identical input SHA256,
request, fixed seed, checkpoint package, and runtime metadata. Coordinates must
match exactly. The decoded forecast comparison includes every saved data
variable, expected NaN locations, and a JSON numerical-difference report.
Compression and chunk layout need not match.

Default prediction tolerances are `rtol=1e-5`, `atol=1e-6`; these are provisional
engineering thresholds, not a measured claim of Aurora parity. Use
`QA_AURORA_PARITY_RTOL` and `QA_AURORA_PARITY_ATOL` only after investigating
reference repeatability and any differences; do not loosen tolerances to conceal
wrong inputs or RNG behavior. A successful comparison writes `parity: passed`.

This checks execution parity, not operational forecast skill. Neither the
historical default nor a frozen snapshot adds the missing sea ice field to
public operational IFS data.

## Local validator tests

```bash
python -m pytest -q tests/test_aurora1p5_qa.py
python -m pytest -q qa/inference/test_aurora1p5_ensemble_e2e.py --service rust
```

The second command skips real inference unless explicitly enabled. The local
unit tests deliberately exercise malformed coordinates, nonfinite predictions,
incorrect initial diagnostics, repeated ensemble members, changed inputs or
runtime provenance, failed jobs, unsafe archives, and ambiguous POST failures.

## CPU production-image smoke on the Linux VM

After building the production image locally on the Linux VM, run:

```bash
python qa/scripts/check_aurora_image.py IMAGE_TAG \
  --report /tmp/aurora-image-smoke.json
```

The host needs Python and Docker access. The script checks the existing local
image without pulling another tag and pins the inspected image ID for the run.
It starts one uniquely named ephemeral container using the production
entrypoint, an internal Redis instance, the HTTP server, prepare worker, and
only the `earth2-cpu` execute class. It uses no host ports, shared mounts, GPU
devices, or external network access and removes that container on completion
or failure. Failures print its last 100 log lines.

Inside the container, the shared Earth2Studio interpreter must provide
Earth2Studio 0.20.0, Microsoft Aurora 2.0.1, and the real Aurora ensemble backend.
The script validates the shipped Earth2 plugin manifests, schemas and example
fixtures, imports their declared readiness modules, and runs Aurora's prepare
check without loading a model. For `e2s-deterministic-earth2` and
`e2s-deterministic-fcn`, it checks the declared schemas, example, and Python
syntax without invoking their checkpoint-resolving constructors; the report
records that scope explicitly. It then checks the actual HTTP health endpoint,
Aurora registration/schema/readiness, rejection of an invalid request with
HTTP 422, and CPU worker registration. The JSON report identifies the tested
image, versions, checked plugins, and HTTP results.

This is a packaging, import, prepare, and HTTP-contract check. It does not
download checkpoints, run a prediction, establish existing models' inference
compatibility, or replace the H100 E2E and numerical parity tests above.
