# e2s-aurora1p5-ensemble

Hourly Aurora 1.5 ensemble forecasts through Earth2Studio's
`Aurora1p5Ensemble` and `run.ensemble`, integrated with PhysicsNeMo Serve's
`Earth2Workflow` model cache, execution, and Zarr artifact lifecycle.

## Inputs and operational scope

The default data source is **ARCO ERA5**. This supports historical evaluation;
it does not provide the latest operational initialization. All 83 model input
variables are required at initialization and six hours earlier, regardless of
which output variables are selected.

A deployment may set `PHYSICSNEMO_SERVE_AURORA_INPUT_FILE` to an **immutable local
NetCDF DataArray**. The plugin then uses Earth2Studio's existing `DataArrayFile`
instead of ARCO. The file must provide exactly the `time`, `variable`, `lat`, and
`lon` dimensions, all required variables in Earth2Studio units, and both the
initialization and its six-hour history. The workflow accepts the dimensions
in any order and transposes them to `time, variable, lat, lon` before
Earth2Studio maps the coordinates. The operator prepares valid, complete inputs.
Mount the file read-only and configure the setting in the execute worker's
environment. Paths are not accepted from inference requests.

This fixed-file mode enables replay and parity. The SHA256 is checked before
and after each forecast. Changing the configured file requires restarting
the execute worker.

## On-demand operational snapshots

The serving deployment needs a snapshot store and an analysis source. This
example uses a shared directory.

```bash
PHYSICSNEMO_SERVE_AURORA_SNAPSHOT_ROOT=/shared/aurora-snapshots
PHYSICSNEMO_SERVE_AURORA_ANALYSIS_TEMPLATE='/shared/qualified-analyses/{cycle:%Y%m%dT%H}.nc'
PHYSICSNEMO_SERVE_AURORA_ANALYSIS_PROVIDER=ecmwf-set-i
```

Choose a snapshot root dedicated to that feed and input recipe. Prepare and
prefetch workers need access to the same shared POSIX store, including
advisory file locks, hard links, and atomic publication. Execute workers
need access to the verified prefetch cache. Use the default pipeline with
prefetch enabled. This mode uses the snapshot root in place of the fixed
input-file setting.

Submit the normal JSON request with a forecast start at 00, 06, 12, or
18 UTC. For a 12:00 start, the CPU prepare hook checks for the cycle's
snapshot and queues a build on a miss. A separate CPU builder fetches
the configured 12:00 and 06:00 analyses, validates them, and assembles the
snapshot. Concurrent requests for the same cycle share one build. The
original run stays queued in prepare while the builder works, including
when a download takes longer than the prepare hook timeout. The deadline is
`PHYSICSNEMO_SERVE_AURORA_SNAPSHOT_DEADLINE_SECONDS`, eight hours from the
first request by default. An invalid analysis or expired cycle yields a
failed forecast request with the input error.

The serving image and local launcher start two builders alongside prepare
when both the snapshot root and a source template are configured. The
builders can acquire different cycles concurrently. A per-cycle lease lets
only one builder acquire each snapshot. Deployments that start worker roles
directly can supervise two instances of
`python plugins/e2s-aurora1p5-ensemble/snapshot_builder.py` using the
Earth2Studio runtime and the same source settings and snapshot store.
Setting only the snapshot root lets a deployment use an external publisher.

The analysis template accepts a local file path or HTTPS URL. It supports
`{cycle:%Y%m%dT%H}` and the `{year}`, `{month}`, `{day}`, and `{hour}`
components. Each file contains one analysis timestamp in an xarray
DataArray with dimensions `time, variable, lat, lon`, all 83 fields, and a
`field_units(variable)` coordinate. The [builder's field and unit list](snapshot_builder.py)
defines the canonical names and units. Inputs cover the global regular
0.25° grid. An optional `land_fraction(lat, lon)` coordinate identifies
valid land and water masks. Unknown sea ice over ocean fails validation.
Publish local deliveries atomically after writing a complete file.

### ECMWF Set I GRIB deliveries

For native Set I input, configure `PHYSICSNEMO_SERVE_AURORA_GRIB_TEMPLATES`
as a JSON array in place of the NetCDF template. This example uses separate
surface and pressure-level files per cycle.

```bash
PHYSICSNEMO_SERVE_AURORA_SNAPSHOT_ROOT=/shared/aurora-set-i-snapshots
PHYSICSNEMO_SERVE_AURORA_GRIB_TEMPLATES='["/shared/set-i/{cycle:%Y%m%dT%H}-sfc.grib","/shared/set-i/{cycle:%Y%m%dT%H}-pl.grib"]'
PHYSICSNEMO_SERVE_AURORA_ANALYSIS_PROVIDER=ecmwf-set-i
```

Supply deterministic ECMWF Set I **analysis** files for each validity on
the global regular 0.25° latitude/longitude grid. The same template can
point to one combined file. A reduced Gaussian delivery needs upstream
interpolation to the configured grid. The plugin decodes the configured
GRIB1/GRIB2 files with ecCodes, checks the analysis type, grid, time, and
required field identifiers, converts supported units, and writes the same
NetCDF snapshot used by inference.

Include the native land-sea mask (`lsm`) with masked sea ice (`ci`). The
decoder retains the native bitmap. The builder permits that bitmap over
cells containing land and requires sea-ice values over fully oceanic cells.
The forecast records a digest of each input GRIB file. A source for the
full Set I product still needs configured delivery. Public IFS Open Data
forecast files provide a different subset and omit the sea-ice input.

Before GPU scheduling, verified prefetch stages the published snapshot by
SHA256 and size. The execute worker opens it for the run and closes it
afterward. The Aurora model remains cached across cycles. Forecast metadata
records the snapshot digest, provider, and the validity and digest of each
source analysis. Use a new snapshot root to test a cold build or change the
provider or input recipe.

## Runtime

The service image installs Earth2Studio 0.20.0 with the Aurora extra and
`microsoft-aurora==2.0.1` in the shared `/opt/physicsnemo-serve-venv` runtime
used by the Earth2Studio plugins. This version includes
the hourly wrapper and the corrected precipitation diagnostic conversion.
The service image uses Torch 2.10.0/CUDA 13.0, TorchVision 0.25.0, PhysicsNeMo
2.2.2, and Warp 1.15.0. The runtime base builds Torch Harmonics against that
Torch version. The external runtime uses the same Aurora packages with its
separate PhysicsNeMo 2.1.1 stack. Existing ensemble plugins pass seeds
explicitly to the newer Gaussian perturbation API to retain seeded repeatability.
Confirm the model is available with:

```bash
/opt/physicsnemo-serve-venv/bin/python -c 'from earth2studio.models.px import Aurora1p5Ensemble; from aurora import AuroraV1p5Ensemble'
```

Pin the same Earth2Studio, Microsoft Aurora, PyTorch, CUDA, and checkpoint
versions for the plugin and parity reference. The manifest uses `earth2-gpu`
for execution and `earth2-cpu` for preparation/readiness. Upstream lists a
48 GB GPU requirement; start at batch size one and measure actual memory on
the configured remote H100. Increasing ensemble size processes additional
batches; increasing batch size raises peak memory.

## Request and outputs

See [examples/default_request.json](examples/default_request.json).

- `forecast_times` must contain one whole-hour UTC timestamp. The timestamp
  can omit the UTC suffix or end in `Z` or `+00:00`. Submit a separate request
  per initialization so each forecast has its own stochastic noise cache.
- `nsteps` defaults to 12 and counts **hours**, with a maximum of 336. The output
  also includes initialization at lead zero, so 12 steps produce 13 leads.
- `nensemble` defaults to two; `batch_size` defaults to one and cannot exceed it.
- `seed` defaults to 1000. Integer zero is valid. A fixed seed reproduces the
  same request within the same runtime and batching; `null` advances the worker's
  random stream. Changing batch size or output cadence does not promise matching
  member trajectories.
- `output_variables` is a unique nonempty list, or `null` for all 90 variables.
  Select a subset to limit storage and artifact download size.

Spread comes from the model's internal stochastic sampling. The workflow uses
`Zero()` initial-condition perturbation and never resets a fixed model seed
for each ensemble batch.

The primary artifact is `forecast.zarr`. Its dimensions are ensemble,
initialization time, hourly lead time, latitude, and longitude. The seven
output-only diagnostic variables (`i10fg`, `blh`, `uvb1h`, `ssrd1h`, `ttr1h`,
`tp1h`, `sf1h`) have `NaN` at initialization by upstream convention. Their later
values are predictions. One-hour accumulated diagnostics retain their upstream
meaning.

`forecast_metadata.json` records the normalized request, input source/hash,
checkpoint package, runtime versions, and cadence. The companion artifact
comes from the published Zarr group's `forecast_metadata` attribute, so a
retry retains the provenance of the stored forecast. Both supported Zarr
backends use the shared `Earth2Workflow` adapter;
set `PHYSICSNEMO_SERVE_E2S_ZARR_BACKEND=python` for the initial upstream parity run.

## Validation

```bash
python scripts/plugin_dev.py check plugins/e2s-aurora1p5-ensemble --through-phase prepare
python scripts/plugin_dev.py check-env plugins/e2s-aurora1p5-ensemble
python scripts/plugin_dev.py run-local plugins/e2s-aurora1p5-ensemble --dry-run
python -m pytest -q tests/test_aurora1p5_ensemble_plugin.py tests/test_aurora1p5_qa.py
```

The unit tests exercise validation, identity perturbation, seed isolation,
nonrepeating unseeded requests, cache lifecycle, snapshot mutation, and staged
artifact publication. They use CPU PyTorch and fake Earth2Studio inference.

For the **real service API end-to-end test and independent Earth2Studio parity
reference**, follow [the QA guide](../../docs/aurora1p5-parity-testing.md). Those
tests must run against the configured remote H100 deployment; a default skip
does not establish GPU correctness or parity.

Upstream references: [model documentation](https://nvidia.github.io/earth2studio/main/modules/generated/models/px/Aurora1p5Ensemble/)
and [Aurora ensemble evaluation](https://github.com/NVIDIA/earth2studio/blob/main/recipes/eval/scorecard/cfg/campaign/aurora1p5ens_2025_scorecard.yaml).
