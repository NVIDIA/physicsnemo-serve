# Native release construction

The [native authoring guide](../../docs/native-workflow-user-guide.md) describes
project generation, release planning, the CPU build host and Lepton GPU gates.
The [serving guide](../../docs/native-worker-serving-integration.md) defines the
worker, readiness and same-slot recovery contracts consumed by a release.

`native_release.py` coordinates immutable compilation identities, verified model
caches, staged bundles, Docker image construction, exact-image inspection and
qualification. `native_release_artifacts.py` seals and retrieves inventories;
the controller rejects changed or unexpected files during extraction.

`native_release_job.py` runs the installed Model Builder inside an ordinary GPU
container. `native_release_http_job.py` qualifies the completed image through its
HTTP API. CFD has separate compile/reference and HTTP drivers. The Lepton adapter
owns finite deadlines, its own jobs and private artifact handoff. It does not
require nested Docker or make Lepton a dependency of the deployed worker.

`Dockerfile.stack` prepares a matched installed SDK from an immutable toolchain
base. `Dockerfile.workflow` builds the C++ workflow host and Rust serving binaries,
then stages the sealed compiled bundle into the runtime image. `Dockerfile.runner`
and `Dockerfile.native` support the lower-level CFD release construction path.
The selected builder/server images and backend must be compatible; their
immutable identities are recorded and rechecked.

Release payloads live under `/opt/physicsnemo-release`. Compiled custom workflow
code lives in the installed host under `/opt/physicsnemo-workflow/lib`. Model
compilation and artifact relocation are construction steps, not request-time
operations. Existing standalone Model Builder commands and Python plugin builds
remain unchanged.

## Standalone CFD image

Run `prepare_release.py` with the qualified CFD build receipt, full and tail
packages, statistics, and pinned request. From the repository root, use the
generated Dockerfile and its release-assets context. On the Linux H100 host,
set `release_assets` to the absolute path of that context and `output_dir` to
an existing writable directory for the `/outputs` mount.

The release inventory and deployment preserve each package's `model_build_sources`
entry. The generated Dockerfile sets `MODEL_BUILD_SOURCE_SHA` to the shared
compilation revision when both packages agree and leaves it empty for mixed
revisions. For older receipts without the map, it uses the receipt's `source_sha`
as the compilation revision.

```sh
docker buildx build --load --tag native-cfd:local \
  --build-context "release-assets=$release_assets" \
  --file "$release_assets/Dockerfile" .
image_config=$(docker image inspect --format '{{.Id}}' native-cfd:local)
docker run --rm --gpus device=0 --publish 8080:8080 \
  --env "PNMS_IMAGE_CONFIG_DIGEST=$image_config" \
  --mount "type=bind,src=$output_dir,dst=/outputs" "$image_config"
```

For a published image, pass its immutable `registry/repository@sha256:<digest>`
reference as both the image argument and the `RELEASE_IMAGE_DIGEST` environment
value. The serving guide's [runtime identity contract](../../docs/native-worker-serving-integration.md)
defines which identity a deployment supplies.

## Manual Lepton CFD qualification

Download the artifact from the successful compile workflow and open the
controller's `summary.json`. For the HTTP workflow, use that file's `node_id`
as `reference_node_id`. Under the `remote_artifacts` directory recorded in the
same summary, use `reference/fields.json` as `reference` and `inputs/drivaerml`
as `input_root`. The HTTP job uses the same node and `/outputs` mount to read
the reference, dataset and checkpoint paths from compilation.

If the summary has no `node_id`, check the saved `job-nodes.log`. For a compile
job retained with the CLI's `--keep-job` flag, recover the ID using
`lep job nodes -i <job_id>` with `job_id` from the controller summary.
