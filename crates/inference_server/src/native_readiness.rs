//! Native readiness checks upload configuration and the live worker lease.
use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::io::{ErrorKind, Read};
use std::path::{Component, Path, PathBuf};
use worker_runtime::identity::RuntimeIdentity;

use crate::plugin_registry::PluginManifest;
use crate::state::{AppState, CachedWorkflowContract};

const PUBLIC_CONTRACT_FILE: &str = "public-contract.json";
const NATIVE_CONFIG_SIZE_LIMIT: u64 = 16 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct NativeExpectation {
    pub workflow_id: String,
    pub deployment_id: String,
    pub worker_slot: String,
    pub executor_class: String,
    pub backend: String,
    pub release_image: String,
    pub runtime_identity: RuntimeIdentity,
    pub bundle_digest: Option<String>,
    pub deployment_sha256: String,
    pub manifest_version: Option<String>,
    pub public_contract_digest: Option<String>,
    public_contract: Option<Value>,
    ingress_root: Option<PathBuf>,
    pub registry_field: String,
    pub lease_key: String,
    pub workflow_cases: Vec<String>,
    pub requires_initialization: bool,
    self_test_policy: &'static str,
    pub operation_id: Option<String>,
}

impl NativeExpectation {
    pub fn from_environment() -> Option<std::result::Result<Self, String>> {
        let path = std::env::var_os("NATIVE_DEPLOYMENT_CONFIG");
        Self::from_config_path(path.as_deref().map(Path::new))
    }

    fn from_config_path(path: Option<&Path>) -> Option<std::result::Result<Self, String>> {
        let path = path.filter(|path| !path.as_os_str().is_empty())?;
        Some(Self::load(path, RuntimeIdentity::from_environment).map_err(|error| error.to_string()))
    }

    fn load(
        path: &Path,
        runtime_identity: impl FnOnce() -> Result<RuntimeIdentity>,
    ) -> Result<Self> {
        ensure!(
            std::fs::metadata(path)?.len() <= NATIVE_CONFIG_SIZE_LIMIT,
            "native config exceeds limit"
        );
        let bytes = std::fs::read(path)?;
        let config: Value = serde_json::from_slice(&bytes)?;
        let text = |key: &str| -> Result<String> {
            Ok(config[key]
                .as_str()
                .with_context(|| format!("missing native {key}"))?
                .to_owned())
        };
        let workflow_id = text("workflow_id")?;
        let deployment_id =
            std::env::var("NATIVE_DEPLOYMENT_ID").unwrap_or_else(|_| workflow_id.clone());
        let worker_slot = std::env::var("NATIVE_WORKER_SLOT").unwrap_or_else(|_| "0".into());
        let executor = text("executor_class")?;
        let device = config["device_index"]
            .as_u64()
            .context("native device_index")?;
        let registry_field =
            format!("native:execute.{executor}.{deployment_id}.{worker_slot}.{device}");
        let lease_key = format!(
            "native:worker-lease:{:x}",
            Sha256::digest(registry_field.as_bytes())
        );
        let backend = config["backend"]
            .as_str()
            .or_else(|| {
                if config["schema_version"] == 1 && config.get("backend").is_none() {
                    return Some("aoti");
                }
                config["workflow"]["models"].as_object()?.values().next()?["backend"].as_str()
            })
            .context("native backend")?
            .to_owned();
        let root = path.parent().context("native config parent")?;
        let inventory = match std::fs::read(root.join("release-inventory.json")) {
            Ok(bytes) => Some(serde_json::from_slice::<Value>(&bytes)?),
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(error) => return Err(error).context("could not read native release inventory"),
        };
        let mut bundle_digest = inventory
            .as_ref()
            .map(|value| {
                value["bundle_digest"]
                    .as_str()
                    .context("native bundle digest")
                    .map(str::to_owned)
            })
            .transpose()?;
        let requires_public_contract = inventory
            .as_ref()
            .and_then(|inventory| inventory["files"].as_array())
            .is_some_and(|files| {
                files
                    .iter()
                    .any(|file| file["path"] == PUBLIC_CONTRACT_FILE)
            });
        let public_contract_digest = config["public_contract_digest"].as_str();
        let public_contract = load_public_contract(
            &root.join(PUBLIC_CONTRACT_FILE),
            requires_public_contract,
            public_contract_digest,
        )?;
        let runtime_identity = runtime_identity()?;
        if let Some(digest) = &bundle_digest {
            runtime_identity.verify_bundle_digest(digest)?;
        } else if let RuntimeIdentity::Bundle(digest) = &runtime_identity {
            bundle_digest = Some(digest.clone());
        }
        let workflow_cases = config["startup_cases"]
            .as_array()
            .map(|cases| {
                cases
                    .iter()
                    .map(|case| {
                        case["name"]
                            .as_str()
                            .context("startup case name")
                            .map(str::to_owned)
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default();
        Ok(Self {
            workflow_id,
            deployment_id,
            worker_slot,
            executor_class: executor,
            backend,
            release_image: runtime_identity.registry_image().unwrap_or_default().into(),
            runtime_identity,
            bundle_digest,
            deployment_sha256: format!("{:x}", Sha256::digest(&bytes)),
            manifest_version: config["manifest_version"].as_str().map(str::to_owned),
            public_contract_digest: public_contract_digest.map(str::to_owned),
            public_contract,
            ingress_root: config["ingress_root"].as_str().map(PathBuf::from),
            registry_field,
            lease_key,
            workflow_cases,
            requires_initialization: config["workflow"]["schema_version"] == 2
                && config["workflow"]["adapter"] == "custom.v1",
            self_test_policy: required_self_test_policy(&config),
            operation_id: std::env::var("NATIVE_DEPLOYMENT_OPERATION_ID").ok(),
        })
    }

    fn check_manifest(&self, manifest: &PluginManifest) -> Result<()> {
        ensure!(
            self.workflow_id == manifest.metadata.id,
            "no matching native deployment is configured"
        );
        ensure!(
            manifest.runtime.kind == "cpp",
            "workflow manifest runtime.kind differs from the native deployment"
        );
        ensure!(
            self.executor_class == manifest.runtime.executor_class,
            "workflow manifest executor_class differs from the native deployment"
        );
        if let Some(version) = &self.manifest_version {
            ensure!(
                version == &manifest.metadata.version,
                "workflow manifest_version differs from the native deployment"
            );
        }
        Ok(())
    }

    pub(crate) fn has_public_contract(&self) -> bool {
        self.public_contract.is_some()
    }

    pub(crate) fn check_contract(&self, contract: &CachedWorkflowContract) -> Result<()> {
        let manifest = &contract.plugin.manifest;
        self.check_manifest(manifest)?;
        let Some(expected) = &self.public_contract else {
            return Ok(());
        };
        let ingress = &manifest.ingress;
        ensure!(
            expected["workflow"] == manifest.metadata.id
                && expected["manifest_version"] == manifest.metadata.version,
            "workflow identity differs from the native public contract"
        );
        ensure!(
            expected["content_types"] == json!(ingress.content_types)
                && expected["default_content_type"] == ingress.default_content_type,
            "workflow content types differ from the native public contract"
        );
        ensure!(
            expected["operations"] == json!(ingress.operations),
            "workflow operations differ from the native public contract"
        );
        let mut input_files = Map::new();
        for file in &ingress.files {
            let max_size_bytes = file
                .max_size_mb
                .checked_mul(1024 * 1024)
                .context("workflow file size exceeds the native public contract limit")?;
            input_files.insert(
                file.name.clone(),
                json!({
                    "required": file.required,
                    "media_types": file.media_types,
                    "max_size_bytes": max_size_bytes,
                }),
            );
        }
        ensure!(
            input_files.len() == ingress.files.len()
                && expected["input_files"] == Value::Object(input_files),
            "workflow file rules differ from the native public contract"
        );
        let request_schema = expected
            .get("request_schema")
            .context("native public contract has no request schema")?;
        let request_schemas = contract.request_schemas.as_ref().map_err(|error| {
            anyhow::anyhow!("native public contract request schemas unavailable: {error}")
        })?;
        ensure!(
            request_schemas
                .keys()
                .all(|content_type| ingress.content_types.contains(content_type)),
            "workflow has an unadvertised request schema outside the native public contract"
        );
        for content_type in &ingress.content_types {
            ensure!(
                request_schemas.get(content_type) == Some(request_schema),
                "workflow request schema for {content_type} differs from the native public contract"
            );
        }
        let schema_contract = contract.schema_contract.as_ref().map_err(|error| {
            anyhow::anyhow!("native public contract result schema unavailable: {error}")
        })?;
        ensure!(
            schema_contract.get("result_schema").is_some()
                && schema_contract.get("result_schema") == expected.get("result_schema"),
            "workflow result schema differs from the native public contract"
        );
        Ok(())
    }

    pub async fn upload_root(&self, artifact_dir: &Path) -> Result<&Path> {
        let root = self
            .ingress_root
            .as_deref()
            .context("native file uploads require a deployment ingress_root")?;
        ensure!(
            root.is_absolute() && !root.components().any(|part| part == Component::ParentDir),
            "native ingress_root must be an absolute path without traversal"
        );
        let absolute_artifact_dir = std::path::absolute(artifact_dir)?;
        ensure!(
            absolute_artifact_dir == root
                || tokio::fs::canonicalize(&absolute_artifact_dir)
                    .await
                    .as_deref()
                    .ok()
                    == Some(root),
            "ARTIFACT_DIR must resolve to the native deployment ingress_root"
        );
        let mut current = PathBuf::new();
        for part in root.components() {
            current.push(part);
            match tokio::fs::symlink_metadata(&current).await {
                Ok(info) => ensure!(
                    info.is_dir(),
                    "native ingress_root must not contain symlinks or non-directory components"
                ),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => break,
                Err(error) => return Err(error).context("could not inspect native ingress_root"),
            }
        }
        Ok(root)
    }
}

fn load_public_contract(
    path: &Path,
    required: bool,
    digest: Option<&str>,
) -> Result<Option<Value>> {
    let info = match std::fs::symlink_metadata(path) {
        Ok(info) => info,
        Err(error) if error.kind() == ErrorKind::NotFound && !required => return Ok(None),
        Err(error) => return Err(error).context("could not read native public contract"),
    };
    ensure!(
        info.is_file() && info.len() <= NATIVE_CONFIG_SIZE_LIMIT,
        "native public contract must be a regular file within the size limit"
    );
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(NATIVE_CONFIG_SIZE_LIMIT + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= NATIVE_CONFIG_SIZE_LIMIT,
        "native public contract exceeds the size limit"
    );
    let digest = digest.context("native public contract has no deployment digest")?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == digest,
        "native public contract digest differs from the deployment"
    );
    let contract: Value =
        serde_json::from_slice(&bytes).context("invalid native public contract JSON")?;
    ensure!(
        contract.is_object(),
        "native public contract must be an object"
    );
    Ok(Some(contract))
}

pub(crate) fn deployment_for_contract<'a>(
    state: &'a AppState,
    contract: &CachedWorkflowContract,
) -> Result<Option<&'a NativeExpectation>> {
    let manifest = &contract.plugin.manifest;
    // A configured native workflow ID stays bound to its deployment even when
    // a mismatched manifest declares another runtime.
    let expects_native = matches!(&state.native_runtime, Some(Ok(expected))
        if expected.workflow_id == manifest.metadata.id);
    if manifest.runtime.kind != "cpp" && !expects_native {
        return Ok(None);
    }
    let expected = state
        .native_runtime
        .as_ref()
        .context("no matching native deployment is configured")?
        .as_ref()
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    expected.check_contract(contract)?;
    Ok(Some(expected))
}

pub(crate) fn requires_upload(manifest: &PluginManifest) -> bool {
    manifest.ingress.files.iter().any(|file| file.required)
}

fn required_self_test_policy(config: &Value) -> &'static str {
    if config["schema_version"] == 1 && config["startup_fixture_path"].is_null() {
        "finite-static-inputs-v1"
    } else {
        "expected-fp32-v1"
    }
}

pub fn unavailable(reason: impl Into<String>) -> Value {
    json!({"schema_version":1,"capabilities":["live-native-readiness-v1"],"ready":false,"reason":reason.into()})
}

pub fn assess(expected: &NativeExpectation, metadata: &Value, owner: &str, ttl: i64) -> Value {
    let check = || -> Result<()> {
        ensure!(
            !owner.is_empty() && ttl > 0 && metadata["worker_instance_id"].as_str() == Some(owner),
            "native worker owner lease is missing, expired or changed"
        );
        for (key, wanted) in [
            ("workflow_id", &expected.workflow_id),
            ("deployment_id", &expected.deployment_id),
            ("worker_slot", &expected.worker_slot),
            ("executor_class", &expected.executor_class),
            ("backend", &expected.backend),
            ("deployment_sha256", &expected.deployment_sha256),
        ] {
            ensure!(
                metadata[key].as_str() == Some(wanted),
                "native {key} differs from the deployed release"
            );
        }
        if let Some(identity) = metadata.get("runtime_identity") {
            ensure!(
                serde_json::from_value::<RuntimeIdentity>(identity.clone())?
                    == expected.runtime_identity,
                "native runtime_identity differs from the deployed execution source"
            );
        } else {
            ensure!(
                expected.runtime_identity.registry_image().is_some(),
                "native runtime_identity is missing"
            );
        }
        if let Some(image) = expected.runtime_identity.registry_image() {
            ensure!(
                metadata["release_image"].as_str() == Some(image),
                "native release_image differs from the deployed release"
            );
        } else {
            ensure!(
                metadata.get("release_image").is_none(),
                "a host bundle or local image must not claim a registry release_image"
            );
        }
        for (key, wanted) in [
            ("bundle_digest", &expected.bundle_digest),
            ("public_contract_digest", &expected.public_contract_digest),
        ] {
            if let Some(wanted) = wanted {
                ensure!(
                    metadata[key].as_str() == Some(wanted),
                    "native {key} differs from the deployed release"
                );
            }
        }
        ensure!(
            metadata["manifest_version"].as_str() == expected.manifest_version.as_deref(),
            "native manifest_version differs from the deployed release"
        );
        ensure!(
            matches!(
                metadata["status"].as_str(),
                Some("available" | "busy" | "executing")
            ),
            "native worker is warming, stopping or failed"
        );
        if let Some(operation) = &expected.operation_id {
            ensure!(
                expected.runtime_identity.registry_image().is_some(),
                "managed fresh storage claims require a registry image"
            );
            let fresh = &metadata["fresh_start"];
            ensure!(
                fresh["schema_version"] == 1
                    && fresh["status"] == "claimed"
                    && fresh["operation_id"].as_str() == Some(operation)
                    && fresh["deployment_id"] == expected.deployment_id
                    && fresh["image"] == expected.release_image,
                "managed native startup has no matching fresh storage claim"
            );
        }
        let warmup = &metadata["model_cache"]["warmup"];
        let report = &warmup["self_test"];
        ensure!(
            warmup["status"] == "succeeded"
                && report["status"] == "passed"
                && report["policy"] == expected.self_test_policy
                && report["models"]
                    .as_array()
                    .is_some_and(|models| !models.is_empty()),
            "native model startup checks have not passed"
        );
        if expected.requires_initialization {
            ensure!(
                report["initialization"]["status"] == "passed"
                    && report["initialization"]["calls"] == 1,
                "native workflow initialization has not passed"
            );
        }
        if !expected.workflow_cases.is_empty() {
            let workflow = &report["workflow"];
            let cases = workflow["cases"]
                .as_array()
                .context("native workflow startup evidence is missing")?;
            let names: std::collections::BTreeSet<_> = cases
                .iter()
                .filter_map(|case| case["name"].as_str())
                .collect();
            ensure!(
                workflow["status"] == "passed"
                    && cases.len() == expected.workflow_cases.len()
                    && names == expected.workflow_cases.iter().map(String::as_str).collect()
                    && cases.iter().all(|case| case["status"] == "passed"),
                "native workflow startup cases have not all passed"
            );
        }
        Ok(())
    };
    let reason = check().err().map(|error| error.to_string());
    let mut response = json!({"schema_version":1,"capabilities":["live-native-readiness-v1"],"ready":reason.is_none(),"reason":reason,
        "workflow_id":expected.workflow_id,"deployment_id":expected.deployment_id,"worker_slot":expected.worker_slot,
        "executor_class":metadata["executor_class"],"backend":metadata["backend"],"release_image":metadata["release_image"],"bundle_digest":metadata["bundle_digest"],
        "runtime_identity":metadata.get("runtime_identity").cloned().unwrap_or_else(|| json!({"kind":"registry-image","value":metadata["release_image"]})),
        "deployment_sha256":metadata["deployment_sha256"],"public_contract_digest":metadata["public_contract_digest"],
        "manifest_version":metadata["manifest_version"],"worker_instance_id":metadata["worker_instance_id"],"status":metadata["status"],
        "startup":metadata["model_cache"]["warmup"]["self_test"],"fresh_start":metadata["fresh_start"],
        "target":{"device_name":metadata["device_name"],"driver_version":metadata["driver_version"],"compute_capability":metadata["compute_capability"],"mig_enabled":metadata["mig_enabled"],"available_memory_mb":metadata["available_memory_mb"],"qualification":metadata["qualification"]}});
    if expected.runtime_identity.registry_image().is_none() {
        response
            .as_object_mut()
            .expect("readiness object")
            .remove("release_image");
    }
    response
}

pub(crate) async fn probe_with_upload_check(
    state: &AppState,
    expected: &NativeExpectation,
    requires_upload: bool,
) -> Value {
    if requires_upload && let Err(error) = expected.upload_root(&state.config.artifact_dir).await {
        return unavailable(error.to_string());
    }
    probe(state, expected).await
}

pub async fn probe(state: &AppState, expected: &NativeExpectation) -> Value {
    let service = state.redis_service.read().await;
    let Some(service) = service.as_ref() else {
        return unavailable("Redis not initialized");
    };
    let mut connection = service.get_connection();
    // One Redis execution observes both the registry row and current owner.
    let snapshot = redis::Script::new(
        "return {redis.call('HGET',KEYS[1],ARGV[1]) or '', redis.call('GET',KEYS[2]) or '', redis.call('PTTL',KEYS[2])}",
    );
    let mut invocation = snapshot.prepare_invoke();
    invocation
        .key("gpu:registry")
        .key(&expected.lease_key)
        .arg(&expected.registry_field);
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(3),
        invocation.invoke_async::<(String, String, i64)>(&mut connection),
    )
    .await;
    match result {
        Ok(Ok((raw, owner, ttl))) => match serde_json::from_str::<Value>(&raw) {
            Ok(metadata) => assess(expected, &metadata, &owner, ttl),
            Err(_) => unavailable("native worker has no valid registry record"),
        },
        _ => unavailable("native ownership lookup failed"),
    }
}

#[cfg(test)]
#[path = "../../worker-runtime/tests/support/mod.rs"]
mod support;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handlers::{get_workflow_readiness, get_workflow_schema, readyz, run_workflow};
    use crate::plugin_registry::{
        PluginIngress, PluginManifest, PythonModuleProbe, RegisteredPlugin,
    };
    use crate::redis_ops::RedisService;
    use axum::{
        body::Body,
        extract::{Request, State},
        http::StatusCode,
    };
    use std::sync::Arc;

    fn expected() -> NativeExpectation {
        NativeExpectation {
            workflow_id: "affine".into(),
            deployment_id: "demo".into(),
            worker_slot: "0".into(),
            executor_class: "native.affine.aoti".into(),
            backend: "aoti".into(),
            release_image: "registry/image@sha256:123".into(),
            runtime_identity: RuntimeIdentity::RegistryImage("registry/image@sha256:123".into()),
            bundle_digest: Some("bundle".into()),
            deployment_sha256: "config".into(),
            manifest_version: Some("1.0".into()),
            public_contract_digest: Some("contract".into()),
            public_contract: None,
            ingress_root: None,
            registry_field: "field".into(),
            lease_key: "lease".into(),
            workflow_cases: vec!["affine".into()],
            requires_initialization: true,
            self_test_policy: "expected-fp32-v1",
            operation_id: None,
        }
    }
    fn metadata() -> Value {
        json!({"workflow_id":"affine","deployment_id":"demo","worker_slot":"0","backend":"aoti","manifest_version":"1.0",
            "executor_class":"native.affine.aoti",
            "public_contract_digest":"contract","release_image":"registry/image@sha256:123","bundle_digest":"bundle","deployment_sha256":"config",
            "status":"available","worker_instance_id":"owner","device_name":"NVIDIA H100 80GB HBM3",
            "model_cache":{"warmup":{"status":"succeeded","self_test":{"status":"passed","policy":"expected-fp32-v1","models":[{"status":"passed"}],
                "initialization":{"status":"passed","calls":1},"workflow":{"status":"passed","cases":[{"name":"affine","status":"passed"}]}}}}})
    }

    #[tokio::test]
    async fn empty_native_config_preserves_redis_readiness() {
        let (_server, qm) = super::support::spawn_test_queue_manager("empty-native-config").await;
        for path in [None, Some(Path::new(""))] {
            let mut state =
                AppState::new_for_testing(crate::config::ServerConfig::from_env().unwrap());
            state.native_runtime = NativeExpectation::from_config_path(path);
            *state.redis_service.write().await = Some(RedisService::new(qm.clone()));
            assert_eq!(readyz(State(Arc::new(state))).await.0, StatusCode::OK);
        }
        assert!(matches!(
            NativeExpectation::from_config_path(Some(Path::new(" "))),
            Some(Err(_))
        ));
    }

    fn native_release_identity() -> Result<RuntimeIdentity> {
        RuntimeIdentity::from_sources(
            Some(&format!("registry/image@sha256:{}", "a".repeat(64))),
            None,
            None,
        )
    }

    fn stage_public_contract(root: &Path, deployment: &mut Value, contract: &[u8]) {
        let digest = format!("{:x}", Sha256::digest(contract));
        deployment["public_contract_digest"] = json!(digest);
        std::fs::write(root.join(PUBLIC_CONTRACT_FILE), contract).unwrap();
        let inventory = json!({
            "bundle_digest": "a".repeat(64),
            "files": [{"path": PUBLIC_CONTRACT_FILE, "sha256": digest, "size_bytes": contract.len()}],
        });
        std::fs::write(root.join("release-inventory.json"), inventory.to_string()).unwrap();
    }

    #[test]
    fn native_config_requires_the_packaged_public_contract_bytes() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let config_path = root.join("deployment.json");
        let contract_path = root.join(PUBLIC_CONTRACT_FILE);
        let mut config = json!({
            "schema_version": 2,
            "workflow_id": "affine",
            "executor_class": "native.affine.tensorrt",
            "backend": "tensorrt",
            "device_index": 0,
        });
        stage_public_contract(root, &mut config, b"{}\n");
        std::fs::write(&config_path, config.to_string()).unwrap();
        let load = || NativeExpectation::load(&config_path, native_release_identity);
        assert!(load().unwrap().has_public_contract());

        std::fs::write(&contract_path, b"{ }\n").unwrap();
        assert!(load().unwrap_err().to_string().contains("contract digest"));

        std::fs::File::create(&contract_path)
            .unwrap()
            .set_len(NATIVE_CONFIG_SIZE_LIMIT + 1)
            .unwrap();
        assert!(load().unwrap_err().to_string().contains("size limit"));

        std::fs::remove_file(contract_path).unwrap();
        assert!(load().unwrap_err().to_string().contains("public contract"));

        std::fs::write(
            root.join("release-inventory.json"),
            json!({"bundle_digest": "a".repeat(64), "files": []}).to_string(),
        )
        .unwrap();
        let legacy = load().unwrap();
        assert!(!legacy.has_public_contract());
        assert_eq!(
            legacy.public_contract_digest.as_deref(),
            config["public_contract_digest"].as_str()
        );
    }

    async fn native_workflow(
        executor_class: &str,
        version: &str,
        ingress_root: Option<&Path>,
        artifact_dir: &Path,
    ) -> (
        super::support::TestRedisServer,
        scicomp_rq::QueueManager,
        Arc<AppState>,
    ) {
        native_workflow_with_contract(executor_class, version, ingress_root, artifact_dir, None)
            .await
    }

    async fn native_workflow_with_contract(
        executor_class: &str,
        version: &str,
        ingress_root: Option<&Path>,
        artifact_dir: &Path,
        public_contract: Option<&[u8]>,
    ) -> (
        super::support::TestRedisServer,
        scicomp_rq::QueueManager,
        Arc<AppState>,
    ) {
        let (server, qm) = super::support::spawn_test_queue_manager("native-workflow").await;
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("deployment.json");
        let mut deployment = json!({
            "schema_version": 2,
            "workflow_id": "affine",
            "executor_class": "native.affine.tensorrt",
            "backend": "tensorrt",
            "manifest_version": "1.0",
            "device_index": 0,
        });
        if let Some(root) = ingress_root {
            deployment["ingress_root"] = json!(root);
        }
        if let Some(contract) = public_contract {
            stage_public_contract(directory.path(), &mut deployment, contract);
        }
        std::fs::write(&path, deployment.to_string()).unwrap();
        let expectation = NativeExpectation::load(&path, native_release_identity).unwrap();
        let mut config = crate::config::ServerConfig::from_env().unwrap();
        config.enabled_plugin_id = None;
        config.artifact_dir = artifact_dir.to_path_buf();
        config.stream_prefix = "native-review:".into();
        let mut state = AppState::new_for_testing(config);
        let mut row = metadata();
        row["deployment_id"] = json!(expectation.deployment_id);
        row["worker_slot"] = json!(expectation.worker_slot);
        row["deployment_sha256"] = json!(expectation.deployment_sha256);
        row["backend"] = json!("tensorrt");
        row["executor_class"] = json!("native.affine.tensorrt");
        row["release_image"] = json!(expectation.release_image);
        row["bundle_digest"] = json!(expectation.bundle_digest);
        row["public_contract_digest"] = json!(expectation.public_contract_digest);
        row["stream"] = json!("native-review:execute.native.affine.tensorrt.demo.0.0");
        row["status"] = json!("busy");
        let mut connection = qm.connection();
        let _: () = redis::cmd("HSET")
            .arg("gpu:registry")
            .arg(&expectation.registry_field)
            .arg(row.to_string())
            .query_async(&mut connection)
            .await
            .unwrap();
        let _: () = redis::cmd("SET")
            .arg(&expectation.lease_key)
            .arg("owner")
            .arg("PX")
            .arg(15000)
            .query_async(&mut connection)
            .await
            .unwrap();
        let request_schema = if public_contract.is_some() {
            "{type: object, properties: {scale: {minimum: 7.047467866478041e-121}}}"
        } else {
            "{type: object}"
        };
        let manifest = PluginManifest::from_yaml_str(&format!(
            r#"
metadata: {{id: affine, display_name: Affine, version: '{version}', description: Native test}}
ingress:
  content_types: [application/json, multipart/form-data]
  default_content_type: application/json
  json_schema_inline: {request_schema}
  form_schema_inline: {request_schema}
  files:
    - {{name: features, required: false, media_types: [application/octet-stream], max_size_mb: 1}}
pipeline:
  stages:
    - {{id: schedule, phase: schedule, handler: schedule, queue: schedule, next: execute}}
    - {{id: execute, phase: execute, handler: native_workflow, queue: execute.{executor_class}, next: results}}
    - {{id: results, phase: results, handler: persist_results, queue: results, next: null}}
runtime: {{kind: cpp, entrypoint: affine, executor_class: {executor_class}}}
resources:
  defaults: {{gpus_required: 1, memory_mb: 100}}
outputs:
  result_schema_inline: {{type: object}}
"#
        ))
        .unwrap();
        manifest.validate().unwrap();
        let plugin = RegisteredPlugin {
            root_dir: directory.path().to_path_buf(),
            manifest_path: directory.path().join("plugin.yaml"),
            manifest,
        };
        let contract = CachedWorkflowContract::build(
            plugin,
            &mut PythonModuleProbe::with_runtime_envs(Default::default()),
        );
        state
            .workflow_registry
            .write()
            .await
            .contracts
            .insert("affine".into(), contract);
        state.native_runtime = Some(Ok(expectation));
        *state.redis_service.write().await = Some(RedisService::new(qm.clone()));
        (server, qm, Arc::new(state))
    }

    async fn configure_ingress(state: &AppState, configure: impl FnOnce(&mut PluginIngress)) {
        let mut registry = state.workflow_registry.write().await;
        let contract = registry.contracts.get_mut("affine").unwrap();
        let mut plugin = contract.plugin.clone();
        configure(&mut plugin.manifest.ingress);
        plugin.manifest.validate().unwrap();
        *contract = CachedWorkflowContract::build(
            plugin,
            &mut PythonModuleProbe::with_runtime_envs(Default::default()),
        );
    }

    async fn assert_native_manifest_mismatch(executor_class: &str, version: &str, reason: &str) {
        let (_server, qm, state) =
            native_workflow(executor_class, version, None, Path::new("artifacts")).await;
        let service_readiness = readyz(State(state.clone())).await;
        let name = axum::extract::Path("affine".to_owned());
        let readiness =
            get_workflow_readiness(State(state.clone()), axum::extract::Path(name.0.clone())).await;
        let response = run_workflow(
            State(state.clone()),
            name,
            Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await;
        for (status, axum::Json(body)) in [readiness, response, service_readiness] {
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
            assert_eq!(body["native"]["ready"], false);
            assert!(
                body["native"]["reason"].as_str().unwrap().contains(reason),
                "{body}"
            );
        }
        let queued = redis::cmd("XLEN")
            .arg("native-review:schedule")
            .query_async::<usize>(&mut qm.connection())
            .await
            .unwrap();
        assert_eq!(queued, 0);
        assert!(state.runs.read().await.is_empty());
    }

    #[tokio::test]
    async fn native_http_rejects_manifest_executor_class_mismatch() {
        assert_native_manifest_mismatch("native.affine.aoti", "1.0", "executor_class").await;
    }

    #[tokio::test]
    async fn native_http_rejects_manifest_version_mismatch() {
        assert_native_manifest_mismatch("native.affine.tensorrt", "2.0", "manifest_version").await;
    }

    #[tokio::test]
    async fn native_http_binds_the_effective_contract_to_the_release() {
        let public_contract = br#"{"content_types":["application/json","multipart/form-data"],"default_content_type":"application/json","input_files":{"features":{"max_size_bytes":1048576,"media_types":["application/octet-stream"],"required":false}},"manifest_version":"1.0","operations":{"allowed":["run"],"default":"run"},"request_schema":{"properties":{"scale":{"minimum":7.047467866478041e-121}},"type":"object"},"result_schema":{"type":"object"},"workflow":"affine"}
"#;
        let (_server, qm, state) = native_workflow_with_contract(
            "native.affine.tensorrt",
            "1.0",
            None,
            Path::new("artifacts"),
            Some(public_contract),
        )
        .await;
        let name = || axum::extract::Path("affine".into());
        let post = || {
            run_workflow(
                State(state.clone()),
                name(),
                Request::builder()
                    .method("POST")
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            )
        };
        let schema = || get_workflow_schema(State(state.clone()), name());
        let readiness = || get_workflow_readiness(State(state.clone()), name());
        assert_eq!(readyz(State(state.clone())).await.0, StatusCode::OK);
        assert_eq!(readiness().await.0, StatusCode::OK);
        let (status, axum::Json(body)) = schema().await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(
            body["public_contract_digest"],
            format!("{:x}", Sha256::digest(public_contract))
        );
        assert_eq!(post().await.0, StatusCode::ACCEPTED);

        let original = state.workflow_registry.read().await.contracts["affine"]
            .plugin
            .clone();
        type ManifestChange = (&'static str, fn(&mut PluginManifest));
        let changes: [ManifestChange; 6] = [
            ("JSON request schema", |manifest| {
                manifest.ingress.json_schema_inline =
                    Some(json!({"type": "object", "maxProperties": 4}));
            }),
            ("multipart request schema", |manifest| {
                manifest.ingress.form_schema_inline =
                    Some(json!({"type": "object", "maxProperties": 4}));
            }),
            ("result schema", |manifest| {
                manifest.outputs.result_schema_inline = Some(json!({"type": "array"}));
            }),
            ("file size", |manifest| {
                manifest.ingress.files[0].max_size_mb = 2;
            }),
            ("content type", |manifest| {
                manifest.ingress.default_content_type = "multipart/form-data".into();
            }),
            ("operations", |manifest| {
                manifest.ingress.operations.allowed.push("extra".into());
            }),
        ];
        for (changed, change) in changes {
            let mut plugin = original.clone();
            change(&mut plugin.manifest);
            plugin.manifest.validate().unwrap();
            let contract = CachedWorkflowContract::build(
                plugin,
                &mut PythonModuleProbe::with_runtime_envs(Default::default()),
            );
            state
                .workflow_registry
                .write()
                .await
                .contracts
                .insert("affine".into(), contract);
            for (status, axum::Json(body)) in [
                readyz(State(state.clone())).await,
                readiness().await,
                schema().await,
                post().await,
            ] {
                assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{changed}: {body}");
                assert_eq!(body["native"]["ready"], false);
                assert!(
                    body["native"]["reason"]
                        .as_str()
                        .unwrap()
                        .contains("public contract"),
                    "{body}"
                );
                assert!(body.get("public_contract_digest").is_none());
            }
        }
        let queued = redis::cmd("XLEN")
            .arg("native-review:schedule")
            .query_async::<usize>(&mut qm.connection())
            .await
            .unwrap();
        assert_eq!((queued, state.runs.read().await.len()), (1, 1));

        state.workflow_registry.write().await.contracts.clear();
        assert_eq!(
            readyz(State(state)).await.0,
            StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[tokio::test]
    async fn native_http_rejects_a_python_manifest_only_for_the_configured_native_workflow() {
        let (_server, qm, state) = native_workflow(
            "native.affine.tensorrt",
            "1.0",
            None,
            Path::new("artifacts"),
        )
        .await;
        let mut registry = state.workflow_registry.write().await;
        let source = registry.contracts["affine"].plugin.clone();
        for name in ["affine", "other-affine"] {
            let mut plugin = source.clone();
            plugin.manifest.metadata.id = name.into();
            plugin.manifest.runtime.kind = "python".into();
            plugin.manifest.runtime.entrypoint = "plugin.py".into();
            plugin.manifest.runtime.executor_class = "python.test".into();
            plugin.manifest.ingress.files[0].required = true;
            plugin.manifest.ingress.json_schema_inline = Some(json!({
                "properties": {"scale": {"type": "number"}},
                "required": ["scale"]
            }));
            let execute = &mut plugin.manifest.pipeline.stages[1];
            execute.handler = "plugin_phase".into();
            execute.queue = "execute.python.test".into();
            plugin.manifest.validate().unwrap();
            let contract = CachedWorkflowContract::build(
                plugin,
                &mut PythonModuleProbe::with_runtime_envs(Default::default()),
            );
            assert!(contract.readiness.ready);
            registry.contracts.insert(name.into(), contract);
        }
        drop(registry);

        let post = |name: &str| {
            run_workflow(
                State(state.clone()),
                axum::extract::Path(name.to_owned()),
                Request::builder()
                    .method("POST")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"operation": false, "parameters": []}"#))
                    .unwrap(),
            )
        };
        let service = readyz(State(state.clone())).await;
        let readiness =
            get_workflow_readiness(State(state.clone()), axum::extract::Path("affine".into()))
                .await;
        let rejected = post("affine").await;
        let queued = redis::cmd("XLEN")
            .arg("native-review:schedule")
            .query_async::<usize>(&mut qm.connection())
            .await
            .unwrap();
        assert_eq!(
            (
                [service.0, readiness.0, rejected.0],
                queued,
                state.runs.read().await.len()
            ),
            ([StatusCode::SERVICE_UNAVAILABLE; 3], 0, 0)
        );
        for (_, axum::Json(body)) in [service, readiness, rejected] {
            assert_eq!(body["native"]["ready"], false);
            assert!(
                body["native"]["reason"]
                    .as_str()
                    .unwrap()
                    .contains("runtime.kind"),
                "{body}"
            );
        }

        let (status, axum::Json(body)) = get_workflow_readiness(
            State(state.clone()),
            axum::extract::Path("other-affine".into()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["readiness"]["ready"], true);
        assert!(body.get("native").is_none());
        let (status, axum::Json(body)) = post("other-affine").await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        assert_eq!(body["operation"], "run");
    }

    #[tokio::test]
    async fn native_http_accepts_matching_manifest_during_worker_replacement() {
        let (_server, qm, state) = native_workflow(
            "native.affine.tensorrt",
            "1.0",
            None,
            Path::new("artifacts"),
        )
        .await;
        let lease_key = &state
            .native_runtime
            .as_ref()
            .unwrap()
            .as_ref()
            .unwrap()
            .lease_key;
        let _: () = redis::cmd("DEL")
            .arg(lease_key)
            .query_async(&mut qm.connection())
            .await
            .unwrap();
        assert_eq!(
            get_workflow_readiness(State(state.clone()), axum::extract::Path("affine".into()))
                .await
                .0,
            StatusCode::SERVICE_UNAVAILABLE
        );
        let (status, axum::Json(response)) = run_workflow(
            State(state),
            axum::extract::Path("affine".into()),
            Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{response}");
    }

    fn multipart_request(
        field: &str,
        value: &str,
        field_content_type: Option<&str>,
        include_file: bool,
    ) -> Request {
        let mut body =
            format!("--boundary\r\nContent-Disposition: form-data; name=\"{field}\"\r\n");
        if let Some(content_type) = field_content_type {
            body.push_str(&format!("Content-Type: {content_type}\r\n"));
        }
        body.push_str(&format!("\r\n{value}\r\n"));
        if include_file {
            body.push_str("--boundary\r\nContent-Disposition: form-data; name=\"features\"; filename=\"data.bin\"\r\nContent-Type: application/octet-stream\r\n\r\nabc\r\n");
        }
        body.push_str("--boundary--\r\n");
        Request::builder()
            .method("POST")
            .header("content-type", "multipart/form-data; boundary=boundary")
            .body(Body::from(body))
            .unwrap()
    }

    #[tokio::test]
    async fn native_http_json_requires_explicit_operation_to_be_a_string() {
        let (_server, qm, state) = native_workflow(
            "native.affine.tensorrt",
            "1.0",
            None,
            Path::new("artifacts"),
        )
        .await;
        configure_ingress(&state, |ingress| {
            ingress.operations.allowed.push("12".into());
        })
        .await;

        let post = |body: Value| {
            run_workflow(
                State(state.clone()),
                axum::extract::Path("affine".into()),
                Request::builder()
                    .method("POST")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
        };

        for operation in [json!(12), json!(true), json!(null), json!([]), json!({})] {
            let (status, axum::Json(response)) = post(json!({"operation": operation})).await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{response}");
        }

        let queued = redis::cmd("XLEN")
            .arg("native-review:schedule")
            .query_async::<usize>(&mut qm.connection())
            .await
            .unwrap();
        assert_eq!(queued, 0);
        assert!(state.runs.read().await.is_empty());

        for (body, operation) in [
            (json!({"parameters": {"operation": false}}), "run"),
            (json!({"operation": "12"}), "12"),
        ] {
            let (status, axum::Json(response)) = post(body).await;
            assert_eq!(status, StatusCode::ACCEPTED, "{response}");
            assert_eq!(response["operation"], operation);
        }
    }

    #[tokio::test]
    async fn native_http_multipart_preserves_operation_names() {
        let (_server, qm, state) = native_workflow(
            "native.affine.tensorrt",
            "1.0",
            None,
            Path::new("artifacts"),
        )
        .await;
        configure_ingress(&state, |ingress| {
            ingress.operations.allowed = ["run", "true", "12", "quoted", r#""quoted""#]
                .map(str::to_owned)
                .to_vec();
        })
        .await;

        let cases = [
            ("true", None, "true"),
            ("12", None, "12"),
            ("true", Some("text/plain; charset=utf-8"), "true"),
            (r#""true""#, None, "true"),
            (r#""quoted""#, None, r#""quoted""#),
            (
                r#""quoted""#,
                Some("application/json; charset=utf-8"),
                "quoted",
            ),
        ];
        let mut accepted = Vec::new();
        for (value, content_type, operation) in cases {
            let (status, axum::Json(response)) = run_workflow(
                State(state.clone()),
                axum::extract::Path("affine".into()),
                multipart_request("operation", value, content_type, false),
            )
            .await;
            assert_eq!(status, StatusCode::ACCEPTED, "{response}");
            assert_eq!(response["operation"], operation, "part body {value}");
            accepted.push((response, operation));
        }

        for (value, content_type) in [("false", None), ("true", Some("application/json"))] {
            let (status, axum::Json(response)) = run_workflow(
                State(state.clone()),
                axum::extract::Path("affine".into()),
                multipart_request("operation", value, content_type, false),
            )
            .await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{response}");
        }

        let queued: redis::streams::StreamRangeReply = redis::cmd("XRANGE")
            .arg("native-review:schedule")
            .arg("-")
            .arg("+")
            .query_async(&mut qm.connection())
            .await
            .unwrap();
        assert_eq!(queued.ids.len(), accepted.len());
        for (entry, (response, operation)) in queued.ids.iter().zip(accepted) {
            let payload: Value =
                serde_json::from_str(&entry.get::<String>("payload").unwrap()).unwrap();
            assert_eq!(payload["run_id"], response["run_id"]);
            assert_eq!(payload["operation"], operation);
            assert_eq!(payload["request"]["raw_fields"]["operation"], operation);
            assert_eq!(payload["parameters"], json!({}));
        }
    }

    #[tokio::test]
    async fn native_http_multipart_separates_controls_from_same_named_uploads() {
        let root = tempfile::tempdir().unwrap();
        let ingress = root.path().canonicalize().unwrap();
        let (_server, qm, state) =
            native_workflow("native.affine.tensorrt", "1.0", Some(&ingress), &ingress).await;
        configure_ingress(&state, |ingress| {
            ingress.operations.allowed.push("refine".into());
            ingress.form_schema_inline =
                Some(json!({"properties":{"scale":{"type":"number"}},"required":["scale"]}));
            for name in ["parameters", "operation"] {
                let mut upload = ingress.files[0].clone();
                upload.name = name.into();
                upload.required = true;
                ingress.files.push(upload);
            }
        })
        .await;

        let body = concat!(
            "--boundary\r\nContent-Disposition: form-data; name=\"parameters\"\r\n",
            "Content-Type: application/json\r\n\r\n{\"scale\":3}\r\n",
            "--boundary\r\nContent-Disposition: form-data; name=\"operation\"\r\n",
            "Content-Type: application/json\r\n\r\n\"refine\"\r\n",
            "--boundary\r\nContent-Disposition: form-data; name=\"parameters\"; filename=\"parameters.bin\"\r\n",
            "Content-Type: application/octet-stream\r\n\r\nparameters-data\r\n",
            "--boundary\r\nContent-Disposition: form-data; name=\"operation\"; filename=\"operation.bin\"\r\n",
            "Content-Type: application/octet-stream\r\n\r\noperation-data\r\n",
            "--boundary\r\nContent-Disposition: form-data; name=\"features\"\r\n\r\nfeatures-data\r\n",
            "--boundary--\r\n",
        );
        let request = Request::builder()
            .method("POST")
            .header("content-type", "multipart/form-data; boundary=boundary")
            .body(Body::from(body))
            .unwrap();
        let (status, axum::Json(response)) =
            run_workflow(State(state), axum::extract::Path("affine".into()), request).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{response}");
        assert_eq!(response["operation"], "refine");

        let queued: redis::streams::StreamRangeReply = redis::cmd("XRANGE")
            .arg("native-review:schedule")
            .arg("-")
            .arg("+")
            .query_async(&mut qm.connection())
            .await
            .unwrap();
        assert_eq!(queued.ids.len(), 1);
        let payload: Value =
            serde_json::from_str(&queued.ids[0].get::<String>("payload").unwrap()).unwrap();
        assert_eq!(payload["operation"], "refine");
        assert_eq!(payload["parameters"], json!({"scale": 3}));
        assert_eq!(
            payload["request"]["raw_fields"],
            json!({"parameters": {"scale": 3}, "operation": "refine"})
        );
        let artifacts = payload["request"]["input_artifacts"].as_array().unwrap();
        assert_eq!(artifacts.len(), 3);
        for (artifact, (name, filename)) in artifacts.iter().zip([
            ("parameters", Some("parameters.bin")),
            ("operation", Some("operation.bin")),
            ("features", None),
        ]) {
            assert_eq!(artifact["field_name"], name);
            assert_eq!(artifact["original_filename"].as_str(), filename);
            let path = Path::new(artifact["storage_path"].as_str().unwrap());
            assert_eq!(
                std::fs::read(path).unwrap(),
                format!("{name}-data").as_bytes()
            );
        }
    }

    #[tokio::test]
    async fn native_http_rejects_non_object_parameters_before_enqueue() {
        let root = tempfile::tempdir().unwrap();
        let ingress = root.path().canonicalize().unwrap();
        let (_server, qm, state) =
            native_workflow("native.affine.tensorrt", "1.0", Some(&ingress), &ingress).await;
        configure_ingress(&state, |ingress| {
            let schema = json!({"properties":{"scale":{"type":"number"}},"required":["scale"]});
            ingress.json_schema_inline = Some(schema.clone());
            ingress.form_schema_inline = Some(schema);
        })
        .await;

        let json_request = |body| {
            Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap()
        };
        let requests = [
            json_request(r#"{"parameters": []}"#),
            json_request("[]"),
            multipart_request("parameters", "[]", None, true),
        ];
        let mut statuses = Vec::new();
        for request in requests {
            let (status, _) = run_workflow(
                State(state.clone()),
                axum::extract::Path("affine".into()),
                request,
            )
            .await;
            statuses.push(status);
        }
        let queued = redis::cmd("XLEN")
            .arg("native-review:schedule")
            .query_async::<usize>(&mut qm.connection())
            .await
            .unwrap();
        assert_eq!(
            (statuses, queued, state.runs.read().await.len()),
            (vec![StatusCode::UNPROCESSABLE_ENTITY; 3], 0, 0)
        );
        for entry in std::fs::read_dir(&ingress).unwrap() {
            let entry = entry.unwrap();
            assert_eq!(entry.file_name(), ".incoming");
            assert!(std::fs::read_dir(entry.path()).unwrap().next().is_none());
        }
    }

    #[tokio::test]
    async fn native_readiness_checks_upload_root_for_required_files() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap().join("uploads");
        let artifact_dir = root.join("different");
        let traversing = root.join("../uploads");
        for (ingress, reason) in [
            (root.as_path(), "ARTIFACT_DIR must resolve"),
            (
                traversing.as_path(),
                "must be an absolute path without traversal",
            ),
        ] {
            let (_server, _qm, state) = native_workflow(
                "native.affine.tensorrt",
                "1.0",
                Some(ingress),
                &artifact_dir,
            )
            .await;
            let workflow_readiness = || {
                get_workflow_readiness(State(state.clone()), axum::extract::Path("affine".into()))
            };
            assert_eq!(readyz(State(state.clone())).await.0, StatusCode::OK);
            assert_eq!(workflow_readiness().await.0, StatusCode::OK);

            for content_types in [
                vec![
                    "application/json".to_owned(),
                    "multipart/form-data".to_owned(),
                ],
                vec!["multipart/form-data".to_owned()],
            ] {
                configure_ingress(&state, |ingress| {
                    ingress.default_content_type = content_types[0].clone();
                    ingress.content_types = content_types;
                    ingress.files[0].required = true;
                })
                .await;
                let service = readyz(State(state.clone())).await;
                let workflow = workflow_readiness().await;
                let submission = run_workflow(
                    State(state.clone()),
                    axum::extract::Path("affine".into()),
                    multipart_request("scale", "3", None, true),
                )
                .await;
                assert_eq!(
                    [service.0, workflow.0, submission.0],
                    [StatusCode::SERVICE_UNAVAILABLE; 3]
                );
                for (_, axum::Json(body)) in [service, workflow, submission] {
                    assert_eq!(body["native"]["ready"], false);
                    assert!(
                        body["native"]["reason"].as_str().unwrap().contains(reason),
                        "{body}"
                    );
                }
            }

            configure_ingress(&state, |ingress| ingress.files[0].required = false).await;
            assert_eq!(readyz(State(state.clone())).await.0, StatusCode::OK);
            assert_eq!(workflow_readiness().await.0, StatusCode::OK);
            assert!(!root.exists());
        }
    }

    #[tokio::test]
    async fn native_http_multipart_uses_absolute_ingress_root_for_relative_artifact_dir() {
        let cwd = std::env::current_dir().unwrap();
        let root = tempfile::tempdir_in(&cwd).unwrap();
        let ingress = root.path().join("artifacts");
        let (_server, qm, state) = native_workflow(
            "native.affine.tensorrt",
            "1.0",
            Some(&ingress),
            ingress.strip_prefix(&cwd).unwrap(),
        )
        .await;
        configure_ingress(&state, |ingress| ingress.files[0].required = true).await;
        let name = axum::extract::Path("affine".to_owned());
        assert_eq!(readyz(State(state.clone())).await.0, StatusCode::OK);
        assert_eq!(
            get_workflow_readiness(State(state.clone()), axum::extract::Path(name.0.clone()))
                .await
                .0,
            StatusCode::OK
        );
        let (status, axum::Json(response)) = run_workflow(
            State(state.clone()),
            axum::extract::Path(name.0.clone()),
            Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"scale":3}"#))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{response}");
        assert!(
            response["error"]
                .as_str()
                .unwrap()
                .contains("multipart/form-data"),
            "{response}"
        );
        assert!(state.runs.read().await.is_empty());
        let (status, axum::Json(response)) = run_workflow(
            State(state),
            name,
            multipart_request("scale", "3", None, true),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{response}");
        let queued: redis::streams::StreamRangeReply = redis::cmd("XRANGE")
            .arg("native-review:schedule")
            .arg("-")
            .arg("+")
            .query_async(&mut qm.connection())
            .await
            .unwrap();
        assert_eq!(queued.ids.len(), 1);
        let payload: Value =
            serde_json::from_str(&queued.ids[0].get::<String>("payload").unwrap()).unwrap();
        let artifact = &payload["request"]["input_artifacts"][0];
        let path = Path::new(artifact["storage_path"].as_str().unwrap());
        assert_eq!(
            path.parent(),
            Some(ingress.join(response["run_id"].as_str().unwrap()).as_path())
        );
        assert_eq!(std::fs::read(path).unwrap(), b"abc");
    }

    #[tokio::test]
    async fn native_http_multipart_checks_artifact_dir_only_when_uploading_a_file() {
        let root = tempfile::tempdir().unwrap();
        let ingress = root.path().join("ingress");
        let artifact_dir = root.path().join("different");
        let (_server, qm, state) = native_workflow(
            "native.affine.tensorrt",
            "1.0",
            Some(&ingress),
            &artifact_dir,
        )
        .await;
        let (status, axum::Json(response)) = run_workflow(
            State(state.clone()),
            axum::extract::Path("affine".to_owned()),
            multipart_request("scale", "3", None, false),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{response}");

        let (status, axum::Json(response)) = run_workflow(
            State(state),
            axum::extract::Path("affine".to_owned()),
            multipart_request("scale", "3", None, true),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{response}");
        assert!(
            response["native"]["reason"]
                .as_str()
                .unwrap()
                .contains("ARTIFACT_DIR must resolve to the native deployment ingress_root"),
            "{response}"
        );
        assert!(!artifact_dir.exists());
        assert!(!ingress.exists());

        let queued: redis::streams::StreamRangeReply = redis::cmd("XRANGE")
            .arg("native-review:schedule")
            .arg("-")
            .arg("+")
            .query_async(&mut qm.connection())
            .await
            .unwrap();
        assert_eq!(queued.ids.len(), 1);
        let payload: Value =
            serde_json::from_str(&queued.ids[0].get::<String>("payload").unwrap()).unwrap();
        assert_eq!(payload["request"]["raw_fields"], json!({"scale": 3}));
        assert_eq!(payload["request"]["input_artifacts"], json!([]));
    }
    #[test]
    fn readiness_loads_backend_for_legacy_and_workflow_deployments() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("deployment.json");
        for (mut config, backend) in [
            (json!({"schema_version":1}), Some("aoti")),
            (
                json!({"schema_version":1,"backend":"tensorrt"}),
                Some("tensorrt"),
            ),
            (json!({"schema_version":1,"backend":null}), None),
            (json!({"schema_version":2}), None),
            (
                json!({"schema_version":3,"workflow":{"models":{"main":{"backend":"tensorrt"}}}}),
                Some("tensorrt"),
            ),
        ] {
            config["workflow_id"] = json!("cfd");
            config["executor_class"] = json!("native.cfd");
            config["device_index"] = json!(0);
            std::fs::write(&path, config.to_string()).unwrap();

            let result = NativeExpectation::load(&path, || {
                RuntimeIdentity::from_sources(None, None, Some(&"a".repeat(64)))
            });
            if let Some(backend) = backend {
                let expectation = result.unwrap_or_else(|error| panic!("{config}: {error}"));
                assert_eq!(expectation.backend, backend, "{config}");
            } else {
                assert_eq!(
                    result.unwrap_err().to_string(),
                    "native backend",
                    "{config}"
                );
            }
        }
    }

    #[test]
    fn readiness_uses_the_deployments_startup_policy() {
        for (config, required) in [
            (json!({"schema_version":1}), "finite-static-inputs-v1"),
            (
                json!({"schema_version":1,"startup_fixture_path":null}),
                "finite-static-inputs-v1",
            ),
            (
                json!({"schema_version":1,"startup_fixture_path":"/release/startup.json"}),
                "expected-fp32-v1",
            ),
            (json!({"schema_version":2}), "expected-fp32-v1"),
            (json!({"schema_version":3}), "expected-fp32-v1"),
        ] {
            let mut expected = expected();
            expected.self_test_policy = required_self_test_policy(&config);
            assert_eq!(expected.self_test_policy, required);
            for policy in ["finite-static-inputs-v1", "expected-fp32-v1", "unknown"] {
                let mut value = metadata();
                value["model_cache"]["warmup"]["self_test"]["policy"] = json!(policy);
                assert_eq!(
                    assess(&expected, &value, "owner", 1000)["ready"],
                    policy == required,
                    "config={config}, policy={policy}"
                );
            }
        }
    }

    #[test]
    fn healthy_busy_native_worker_remains_ready() {
        let mut value = metadata();
        value["status"] = json!("busy");
        assert_eq!(assess(&expected(), &value, "owner", 1000)["ready"], true);
    }

    #[test]
    fn legacy_unversioned_native_worker_remains_ready() {
        let mut wanted = expected();
        wanted.manifest_version = None;
        let mut value = metadata();
        value.as_object_mut().unwrap().remove("manifest_version");
        assert_eq!(assess(&wanted, &value, "owner", 1000)["ready"], true);
    }

    #[test]
    fn host_bundle_readiness_requires_matching_typed_identity_without_image_claim() {
        let digest = "a".repeat(64);
        let mut wanted = expected();
        wanted.runtime_identity = RuntimeIdentity::Bundle(digest.clone());
        wanted.release_image = String::new();
        wanted.bundle_digest = Some(digest.clone());
        let mut value = metadata();
        value.as_object_mut().unwrap().remove("release_image");
        value["runtime_identity"] = json!({"kind":"bundle","value":digest});
        value["bundle_digest"] = json!(digest);
        assert_eq!(
            assess(&wanted, &value, "owner", 1000)["ready"],
            true,
            "a host native worker does not have a registry image"
        );
        assert!(
            assess(&wanted, &value, "owner", 1000)
                .get("release_image")
                .is_none()
        );
        value["runtime_identity"]["kind"] = json!("image-config");
        assert_eq!(assess(&wanted, &value, "owner", 1000)["ready"], false);
    }
    #[test]
    fn local_image_readiness_checks_config_identity_and_rejects_registry_claims() {
        let digest = format!("sha256:{}", "b".repeat(64));
        let mut wanted = expected();
        wanted.runtime_identity = RuntimeIdentity::ImageConfig(digest.clone());
        wanted.release_image = String::new();
        let mut value = metadata();
        value.as_object_mut().unwrap().remove("release_image");
        value["runtime_identity"] = json!({"kind":"image-config","value":digest});
        assert_eq!(assess(&wanted, &value, "owner", 1000)["ready"], true);
        value["runtime_identity"]["value"] = json!(format!("sha256:{}", "c".repeat(64)));
        assert_eq!(assess(&wanted, &value, "owner", 1000)["ready"], false);
        value["runtime_identity"]["value"] = json!(digest);
        value["release_image"] = json!("registry/image@sha256:123");
        assert_eq!(assess(&wanted, &value, "owner", 1000)["ready"], false);
    }
    #[test]
    fn stale_registry_or_changed_owner_cannot_pass_readiness() {
        for (owner, ttl) in [("", -2), ("other", 1000), ("owner", 0)] {
            assert_eq!(
                assess(&expected(), &metadata(), owner, ttl)["ready"],
                false,
                "owner={owner}, ttl={ttl}"
            );
        }
    }
    #[test]
    fn warming_wrong_release_and_bad_workflow_stay_unready() {
        for key in [
            "status",
            "executor_class",
            "bundle_digest",
            "deployment_sha256",
            "backend",
            "manifest_version",
            "public_contract_digest",
        ] {
            let mut value = metadata();
            value[key] = json!("wrong");
            assert_eq!(
                assess(&expected(), &value, "owner", 1000)["ready"],
                false,
                "{key}"
            );
        }
        let mut value = metadata();
        value["model_cache"]["warmup"]["self_test"]["workflow"]["status"] = json!("failed");
        assert_eq!(assess(&expected(), &value, "owner", 1000)["ready"], false);
    }
    #[test]
    fn managed_readiness_requires_the_actual_fresh_start_claim() {
        let mut expected = expected();
        expected.operation_id = Some("operation".into());
        let mut value = metadata();
        value["fresh_start"] = json!({"schema_version":1,"status":"claimed","operation_id":"operation","deployment_id":"demo","image":expected.release_image});
        assert_eq!(assess(&expected, &value, "owner", 1000)["ready"], true);
        value["fresh_start"]["operation_id"] = json!("another");
        assert_eq!(assess(&expected, &value, "owner", 1000)["ready"], false);
    }
    #[tokio::test]
    async fn api_readyz_observes_live_redis_owner_and_ignores_busy_capacity() {
        use axum::{extract::State, http::StatusCode};
        let (_server, qm) = super::support::spawn_test_queue_manager("native-api-readiness").await;
        let mut state = AppState::new_for_testing(crate::config::ServerConfig::from_env().unwrap());
        let expectation = expected();
        state.native_runtime = Some(Ok(expectation.clone()));
        *state.redis_service.write().await = Some(crate::redis_ops::RedisService::new(qm.clone()));
        let state = std::sync::Arc::new(state);
        let mut connection = qm.connection();
        let mut metadata = metadata();
        metadata["status"] = json!("warming");
        let _: () = redis::cmd("HSET")
            .arg("gpu:registry")
            .arg(&expectation.registry_field)
            .arg(metadata.to_string())
            .query_async(&mut connection)
            .await
            .unwrap();
        let _: () = redis::cmd("SET")
            .arg(&expectation.lease_key)
            .arg("owner")
            .arg("PX")
            .arg(15000)
            .query_async(&mut connection)
            .await
            .unwrap();
        assert_eq!(
            crate::handlers::readyz(State(state.clone())).await.0,
            StatusCode::SERVICE_UNAVAILABLE
        );
        metadata["status"] = json!("busy");
        let _: () = redis::cmd("HSET")
            .arg("gpu:registry")
            .arg(&expectation.registry_field)
            .arg(metadata.to_string())
            .query_async(&mut connection)
            .await
            .unwrap();
        assert_eq!(
            crate::handlers::readyz(State(state.clone())).await.0,
            StatusCode::OK
        );
        let _: () = redis::cmd("DEL")
            .arg(&expectation.lease_key)
            .query_async(&mut connection)
            .await
            .unwrap();
        assert_eq!(
            crate::handlers::readyz(State(state)).await.0,
            StatusCode::SERVICE_UNAVAILABLE
        );
    }
}
