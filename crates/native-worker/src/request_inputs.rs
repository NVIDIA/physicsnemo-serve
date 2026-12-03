//! Admit immutable release inputs and run-owned multipart files before C++ sees paths.
use crate::deployment::{InputArtifact, WorkflowDeploymentConfig};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, path::Path};
use tokio::{
    fs,
    io::{AsyncReadExt, AsyncWriteExt},
};

pub struct AdmittedInputs {
    pub paths: Map<String, Value>,
    pub metadata: Map<String, Value>,
    owned: Option<OwnedInputs>,
}
impl AdmittedInputs {
    pub(crate) fn take_owned(&mut self) -> Option<OwnedInputs> {
        self.owned.take()
    }
}

/// Ownership moves from admission into the queued native command. Dropping a
/// request future cannot remove inputs while C++ is still using them.
pub(crate) struct OwnedInputs {
    root: std::path::PathBuf,
    #[cfg(target_os = "linux")]
    owner_marker: Option<std::path::PathBuf>,
}
impl OwnedInputs {
    fn create(root: std::path::PathBuf) -> Result<Self> {
        std::fs::create_dir_all(root.parent().context("attempt input parent")?)?;
        std::fs::create_dir(&root)?;
        let owned = Self {
            root,
            #[cfg(target_os = "linux")]
            owner_marker: None,
        };
        #[cfg(target_os = "linux")]
        let owned = restart_cleanup::mark(owned)?;
        Ok(owned)
    }
}
impl Drop for OwnedInputs {
    fn drop(&mut self) {
        match std::fs::remove_dir_all(&self.root) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                tracing::warn!(path=%self.root.display(),%error,"failed to remove admitted attempt inputs");
            }
            _ => {
                #[cfg(target_os = "linux")]
                if let Some(marker) = &self.owner_marker
                    && let Err(error) = std::fs::remove_file(marker)
                    && error.kind() != std::io::ErrorKind::NotFound
                {
                    tracing::warn!(path=%marker.display(),%error,"failed to remove attempt input owner");
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub fn reclaim_abandoned(artifact_root: std::path::PathBuf) {
    // A slow shared filesystem must not hold up the worker's readiness or
    // its bounded shutdown.
    if let Err(error) = std::thread::Builder::new()
        .name("native-input-reclaim".into())
        .spawn(move || {
            let result = restart_cleanup::Owner::current()
                .and_then(|current| restart_cleanup::sweep(&artifact_root, &current));
            if let Err(error) = result {
                tracing::warn!(%error, "failed to reclaim abandoned native input copies");
            }
        })
    {
        tracing::warn!(%error, "failed to start native input reclamation");
    }
}

#[derive(Deserialize)]
struct UploadedArtifact {
    field_name: String,
    artifact_id: String,
    media_type: String,
    size_bytes: u64,
    storage_path: std::path::PathBuf,
    sha256: String,
}

async fn no_symlinks(path: &Path) -> Result<()> {
    ensure!(path.is_absolute(), "admitted input path must be absolute");
    let mut current = std::path::PathBuf::new();
    for part in path.components() {
        ensure!(
            !matches!(part, std::path::Component::ParentDir),
            "input path contains traversal"
        );
        current.push(part);
        ensure!(
            !fs::symlink_metadata(&current)
                .await?
                .file_type()
                .is_symlink(),
            "input path contains a symlink"
        );
    }
    Ok(())
}

/// Attempt copies remain owned during admission, queued submission and C++ use.
/// Their owner removes them once the actual native call finishes or is discarded.
pub async fn admit_inputs(
    config: &WorkflowDeploymentConfig,
    payload: &Value,
    run_id: &str,
    output_dir: &Path,
) -> Result<AdmittedInputs> {
    if let Some(version) = &config.manifest_version {
        ensure!(
            payload["manifest_version"].as_str() == Some(version),
            "request manifest_version differs from deployed workflow"
        );
    }
    let mut admitted = AdmittedInputs {
        paths: Map::new(),
        metadata: Map::new(),
        owned: None,
    };
    for (name, input) in &config.input_artifacts {
        let (path, size, digest) = match input {
            InputArtifact::Local(asset) => {
                crate::inputs::verify_file(&asset.path, asset.size_bytes, &asset.sha256).await?;
                (asset.path.clone(), asset.size_bytes, asset.sha256.clone())
            }
            InputArtifact::Remote(object) => (
                crate::inputs::materialize(object, &config.input_cache).await?,
                object.size_bytes,
                object.sha256.clone(),
            ),
        };
        admitted.paths.insert(name.clone(), json!(path));
        admitted.metadata.insert(
            name.clone(),
            json!({"artifact_id":name,"size_bytes":size,
            "sha256":digest,"media_type":"application/octet-stream","source":"release"}),
        );
    }
    let supplied = payload
        .pointer("/request/input_artifacts")
        .cloned()
        .unwrap_or(json!([]));
    let artifacts: Vec<UploadedArtifact> = serde_json::from_value(supplied)
        .context("invalid native request artifact descriptors (digest required)")?;
    ensure!(
        artifacts.len() <= config.input_files.len(),
        "undeclared or duplicate request files"
    );
    if !artifacts.is_empty() {
        ensure!(
            payload
                .pointer("/request/content_type")
                .and_then(Value::as_str)
                == Some("multipart/form-data"),
            "native request files require multipart ingress"
        );
        let run_key = format!("{:x}", Sha256::digest(run_id.as_bytes()));
        // ArtifactStore excludes .cache: ordinary output retention cannot unlink
        // bytes that a cancelled native call may still be reading.
        let root = config
            .artifact_root
            .join(".cache")
            .join("native-inputs")
            .join(run_key)
            .join(output_dir.file_name().context("attempt input directory")?);
        admitted.owned =
            Some(tokio::task::spawn_blocking(move || OwnedInputs::create(root)).await??);
    }
    let mut names = BTreeSet::new();
    for artifact in artifacts {
        let name = &artifact.field_name;
        let rule = config
            .input_files
            .get(name)
            .context("undeclared native request file")?;
        ensure!(
            names.insert(name.clone()) && !admitted.paths.contains_key(name),
            "duplicate or conflicting native input name"
        );
        ensure!(
            rule.media_types.contains(&artifact.media_type),
            "request file media type is not admitted"
        );
        ensure!(
            artifact.size_bytes <= rule.max_size_bytes,
            "request file exceeds declared size limit"
        );
        crate::request::validate_digest(&artifact.sha256)?;
        uuid::Uuid::parse_str(&artifact.artifact_id).context("invalid request artifact ID")?;
        ensure!(
            !run_id.is_empty()
                && run_id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')),
            "invalid admitted run identity"
        );
        let root = config
            .ingress_root
            .as_ref()
            .context("missing trusted ingress root")?;
        no_symlinks(root).await?;
        no_symlinks(&artifact.storage_path).await?;
        let expected = fs::canonicalize(root.join(run_id)).await?;
        let source = fs::canonicalize(&artifact.storage_path).await?;
        ensure!(
            expected.starts_with(fs::canonicalize(root).await?)
                && source.parent() == Some(expected.as_path())
                && source
                    .file_name()
                    .and_then(|v| v.to_str())
                    .is_some_and(|v| v.starts_with(&(artifact.artifact_id.clone() + "-"))),
            "request artifact does not belong to this run"
        );
        ensure!(
            fs::symlink_metadata(&source).await?.is_file(),
            "request artifact must be a regular file"
        );
        ensure!(
            fs::metadata(&source).await?.len() == artifact.size_bytes,
            "request artifact size differs"
        );
        let owned = admitted
            .owned
            .as_ref()
            .expect("upload input root")
            .root
            .join(name);
        let mut input = fs::File::open(&source).await?;
        let mut output = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&owned)
            .await?;
        let mut digest = Sha256::new();
        let mut size = 0_u64;
        let mut buffer = vec![0u8; 64 * 1024];
        loop {
            let count = input.read(&mut buffer).await?;
            if count == 0 {
                break;
            }
            size = size
                .checked_add(count as u64)
                .context("request file size overflow")?;
            ensure!(
                size <= artifact.size_bytes,
                "request artifact grew during admission"
            );
            output.write_all(&buffer[..count]).await?;
            digest.update(&buffer[..count]);
        }
        output.flush().await?;
        ensure!(
            size == artifact.size_bytes && format!("{:x}", digest.finalize()) == artifact.sha256,
            "request artifact SHA256/size mismatch"
        );
        drop(output);
        let mut permissions = fs::metadata(&owned).await?.permissions();
        permissions.set_readonly(true);
        fs::set_permissions(&owned, permissions).await?;
        admitted.paths.insert(name.clone(), json!(owned));
        admitted.metadata.insert(
            name.clone(),
            json!({"artifact_id":artifact.artifact_id,"size_bytes":size,
            "sha256":artifact.sha256,"media_type":artifact.media_type,"source":"request"}),
        );
    }
    for (name, rule) in &config.input_files {
        ensure!(
            !rule.required || names.contains(name),
            "missing required native request file: {name}"
        );
    }
    validate_raw_inputs(config, &payload["parameters"], &admitted.paths).await?;
    Ok(admitted)
}

async fn validate_raw_inputs(
    config: &WorkflowDeploymentConfig,
    parameters: &Value,
    inputs: &Map<String, Value>,
) -> Result<()> {
    if config.workflow["adapter"] != "tensor.v1" {
        return Ok(());
    }
    let mapping = &config.workflow["tensor_adapter"];
    let Some(tensors) = mapping["inputs"].as_object() else {
        return Ok(());
    };
    for (name, entry) in tensors {
        if entry["codec"] != "raw-fp32-le" {
            continue;
        }
        let alias = mapping["model_alias"]
            .as_str()
            .context("raw tensor model alias")?;
        let package = config.workflow["models"][alias]["package_path"]
            .as_str()
            .context("raw tensor package")?;
        let manifest: Value =
            serde_json::from_slice(&fs::read(Path::new(package).join("model.json")).await?)?;
        let tensor = manifest["inputs"]
            .as_array()
            .context("model input signature")?
            .iter()
            .find(|spec| spec["name"].as_str() == Some(name))
            .context("unknown raw tensor name")?;
        let shape = tensor["shape"]
            .as_array()
            .context("static model input shape")?;
        let mut bytes = 4_u64;
        for dimension in shape {
            bytes = bytes
                .checked_mul(
                    dimension
                        .as_u64()
                        .filter(|n| *n > 0)
                        .context("positive static tensor dimension required")?,
                )
                .context("raw tensor size overflow")?;
        }
        let limit = config.workflow["limits"]["max_tensor_bytes"]
            .as_u64()
            .unwrap_or(64 * 1024 * 1024);
        ensure!(
            tensor["dtype"] == "float32" && bytes <= limit.min(256 * 1024 * 1024),
            "unsupported or oversized raw tensor"
        );
        let field = entry["request_field"]
            .as_str()
            .context("raw tensor request field")?;
        let descriptor = &parameters[field];
        ensure!(
            descriptor.as_object().is_some_and(|v| v.len() == 6)
                && descriptor["dtype"] == "float32"
                && descriptor["shape"] == tensor["shape"]
                && descriptor["byte_order"] == "little"
                && descriptor["layout"] == "contiguous"
                && descriptor["size_bytes"].as_u64() == Some(bytes),
            "raw tensor descriptor differs from compiled signature"
        );
        let admitted = descriptor["artifact"]
            .as_str()
            .context("raw tensor artifact name")?;
        let path = inputs
            .get(admitted)
            .and_then(Value::as_str)
            .context("raw tensor artifact is not admitted")?;
        ensure!(
            fs::metadata(path).await?.len() == bytes,
            "raw tensor file differs from compiled byte count"
        );
        let data = fs::read(path).await?;
        ensure!(
            data.chunks_exact(4)
                .all(|v| f32::from_le_bytes(v.try_into().expect("four bytes")).is_finite()),
            "raw tensor contains non-finite float32"
        );
    }
    Ok(())
}

#[cfg(any(target_os = "linux", all(test, unix)))]
mod restart_cleanup {
    use serde::{Deserialize, Serialize};
    use std::{
        fs,
        io::{self, Read},
        os::unix::fs::OpenOptionsExt,
        path::Path,
    };

    #[cfg(target_os = "linux")]
    use std::{io::Write, os::unix::fs::MetadataExt};

    const OWNER_EXTENSION: &str = "owner";
    const MAX_OWNER_BYTES: usize = 512;

    #[derive(Deserialize, Serialize)]
    #[serde(deny_unknown_fields)]
    pub(super) struct Owner {
        pub(super) boot_id: String,
        pub(super) pid_namespace: u64,
        pub(super) pid: u32,
    }

    impl Owner {
        #[cfg(target_os = "linux")]
        pub(super) fn current() -> io::Result<Self> {
            let boot_id = fs::read_to_string("/proc/sys/kernel/random/boot_id")?;
            let boot_id = uuid::Uuid::parse_str(boot_id.trim())
                .map_err(io::Error::other)?
                .to_string();
            Ok(Self {
                boot_id,
                pid_namespace: fs::metadata("/proc/self/ns/pid")?.ino(),
                pid: std::process::id(),
            })
        }

        fn stopped_in(&self, current: &Self) -> bool {
            if self.boot_id != current.boot_id || self.pid_namespace != current.pid_namespace {
                return false;
            }
            let Ok(pid) = libc::pid_t::try_from(self.pid) else {
                return false;
            };
            if pid <= 0 || self.pid == current.pid {
                return false;
            }
            // SAFETY: pid is positive and signal zero never delivers a signal.
            // Only ESRCH proves absence. An unrelated process that reused the
            // PID, or an inaccessible owner, keeps the copy out of the sweep.
            (unsafe { libc::kill(pid, 0) }) == -1
                && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
        }
    }

    fn is_attempt(name: &str) -> bool {
        uuid::Uuid::parse_str(name).is_ok_and(|uuid| {
            uuid.get_version() == Some(uuid::Version::Random) && uuid.to_string() == name
        })
    }

    #[cfg(target_os = "linux")]
    fn write_marker(marker: &Path, owner: &Owner) -> io::Result<()> {
        let mut bytes = serde_json::to_vec(owner).map_err(io::Error::other)?;
        bytes.push(b'\n');
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(marker)?;
        if let Err(error) = file.write_all(&bytes) {
            drop(file);
            if let Err(cleanup) = fs::remove_file(marker) {
                tracing::warn!(path=%marker.display(),%cleanup,"failed to remove incomplete input owner");
            }
            return Err(error);
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    pub(super) fn mark(mut owned: super::OwnedInputs) -> io::Result<super::OwnedInputs> {
        let Some(attempt) = owned.root.file_name().and_then(|name| name.to_str()) else {
            return Ok(owned);
        };
        if !is_attempt(attempt) {
            return Ok(owned);
        }
        let marker = owned.root.with_extension(OWNER_EXTENSION);
        match Owner::current().and_then(|owner| write_marker(&marker, &owner)) {
            Ok(()) => owned.owner_marker = Some(marker),
            Err(error) => {
                tracing::warn!(%error, "native input copy will not be eligible for restart cleanup");
                // Use a basename outside the sweep's namespace, including
                // when an existing marker made exclusive creation fail.
                let unmarked = owned.root.with_file_name(format!("unmarked-{attempt}"));
                fs::create_dir(&unmarked)?;
                if let Err(error) = fs::remove_dir(&owned.root) {
                    tracing::warn!(path=%owned.root.display(),%error,"failed to remove empty input attempt");
                }
                owned.root = unmarked;
            }
        }
        Ok(owned)
    }

    fn is_run_key(name: &str) -> bool {
        name.len() == 64
            && name
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    }

    fn read_marker(marker: &Path) -> Option<Owner> {
        let file = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(marker)
            .ok()?;
        if !file.metadata().ok()?.is_file() {
            return None;
        }
        let mut bytes = Vec::new();
        file.take((MAX_OWNER_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .ok()?;
        if bytes.len() > MAX_OWNER_BYTES {
            return None;
        }
        serde_json::from_slice(bytes.strip_suffix(b"\n")?).ok()
    }

    pub(super) fn sweep(artifact_root: &Path, current: &Owner) -> io::Result<()> {
        let cache = artifact_root.join(".cache");
        let inputs = cache.join("native-inputs");
        for directory in [&cache, &inputs] {
            match fs::symlink_metadata(directory) {
                Ok(metadata) if metadata.is_dir() => {}
                Ok(_) => return Ok(()),
                Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
                Err(error) => return Err(error),
            }
        }
        for run in fs::read_dir(inputs)? {
            let run = run?;
            if !run.file_name().to_str().is_some_and(is_run_key) || !run.file_type()?.is_dir() {
                continue;
            }
            for marker in fs::read_dir(run.path())? {
                let marker = marker?;
                let name = marker.file_name();
                let Some(attempt) = name.to_str().and_then(|name| name.strip_suffix(".owner"))
                else {
                    continue;
                };
                if !is_attempt(attempt) || !marker.file_type()?.is_file() {
                    continue;
                }
                if !read_marker(&marker.path()).is_some_and(|owner| owner.stopped_in(current)) {
                    continue;
                }
                let root = run.path().join(attempt);
                match fs::symlink_metadata(&root) {
                    Ok(metadata) if metadata.is_dir() => {
                        if let Err(error) = fs::remove_dir_all(&root) {
                            tracing::warn!(path=%root.display(),%error,"failed to remove abandoned input copy");
                            continue;
                        }
                    }
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    _ => continue,
                }
                if let Err(error) = fs::remove_file(marker.path())
                    && error.kind() != io::ErrorKind::NotFound
                {
                    tracing::warn!(path=%marker.path().display(),%error,"failed to remove abandoned input owner");
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::{
            os::unix::{fs::symlink, process::ExitStatusExt},
            path::PathBuf,
            process::{Child, Command},
        };

        struct Sleeper(Child);
        impl Drop for Sleeper {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }

        fn write_owner(attempt: &Path, owner: &Owner) {
            let mut bytes = serde_json::to_vec(owner).unwrap();
            bytes.push(b'\n');
            fs::write(attempt.with_extension(OWNER_EXTENSION), bytes).unwrap();
        }

        fn write_attempt(root: &Path, owner: Option<&Owner>) -> PathBuf {
            let attempt = root.join(uuid::Uuid::new_v4().to_string());
            fs::create_dir(&attempt).unwrap();
            if let Some(owner) = owner {
                write_owner(&attempt, owner);
            }
            fs::write(attempt.join("tensor"), b"admitted bytes").unwrap();
            attempt
        }

        #[test]
        fn reclaim_copies_only_after_the_local_owner_is_killed() {
            let temp = tempfile::tempdir().unwrap();
            let run = temp
                .path()
                .join(".cache/native-inputs")
                .join("a".repeat(64));
            fs::create_dir_all(&run).unwrap();
            #[cfg(target_os = "linux")]
            let current = Owner::current().unwrap();
            #[cfg(not(target_os = "linux"))]
            let current = Owner {
                boot_id: uuid::Uuid::new_v4().to_string(),
                pid_namespace: 1,
                pid: std::process::id(),
            };
            let mut sleeper = Sleeper(Command::new("sleep").arg("60").spawn().unwrap());
            let previous = Owner {
                boot_id: current.boot_id.clone(),
                pid_namespace: current.pid_namespace,
                pid: sleeper.0.id(),
            };
            let orphan = write_attempt(&run, Some(&previous));
            let live = write_attempt(&run, Some(&current));
            let foreign = write_attempt(
                &run,
                Some(&Owner {
                    boot_id: previous.boot_id.clone(),
                    pid_namespace: current.pid_namespace ^ 1,
                    pid: previous.pid,
                }),
            );
            let legacy = write_attempt(&run, None);
            let incomplete = write_attempt(&run, None);
            fs::write(
                incomplete.with_extension(OWNER_EXTENSION),
                serde_json::to_vec(&previous).unwrap(),
            )
            .unwrap();

            let outside = temp.path().join("outside");
            fs::create_dir(&outside).unwrap();
            let external = write_attempt(&outside, Some(&previous));
            symlink(&outside, run.with_file_name("b".repeat(64))).unwrap();
            let linked_attempt = run.join(uuid::Uuid::new_v4().to_string());
            symlink(&external, &linked_attempt).unwrap();
            write_owner(&linked_attempt, &previous);
            let linked_marker = write_attempt(&run, None);
            symlink(
                external.with_extension(OWNER_EXTENSION),
                linked_marker.with_extension(OWNER_EXTENSION),
            )
            .unwrap();

            sweep(temp.path(), &current).unwrap();
            assert!(
                orphan.exists(),
                "an earlier live process still owns its data"
            );
            sleeper.0.kill().unwrap();
            assert_eq!(sleeper.0.wait().unwrap().signal(), Some(libc::SIGKILL));

            sweep(temp.path(), &current).unwrap();
            assert!(!orphan.exists(), "SIGKILL must not strand the attempt copy");
            assert!(!orphan.with_extension(OWNER_EXTENSION).exists());
            assert!(live.join("tensor").is_file());
            assert!(foreign.join("tensor").is_file());
            assert!(legacy.join("tensor").is_file());
            assert!(incomplete.join("tensor").is_file());
            assert!(linked_attempt.is_symlink());
            assert!(linked_marker.join("tensor").is_file());
            assert!(external.join("tensor").is_file());
            assert!(run.is_dir(), "admission may still use the run parent");
        }

        #[cfg(target_os = "linux")]
        #[test]
        fn ordinary_drop_cleans_the_marker_and_marker_conflicts_keep_admission_working() {
            let temp = tempfile::tempdir().unwrap();
            let attempt = temp.path().join(uuid::Uuid::new_v4().to_string());
            let marker = attempt.with_extension(OWNER_EXTENSION);
            let owned = super::super::OwnedInputs::create(attempt.clone()).unwrap();
            assert_eq!(owned.root, attempt);
            assert_eq!(read_marker(&marker).unwrap().pid, std::process::id());
            drop(owned);
            assert!(!attempt.exists());
            assert!(!marker.exists());

            fs::write(&marker, b"existing marker").unwrap();
            let owned = super::super::OwnedInputs::create(attempt.clone()).unwrap();
            assert_ne!(owned.root, attempt);
            let unmarked = owned.root.clone();
            assert!(!is_attempt(unmarked.file_name().unwrap().to_str().unwrap()));
            fs::write(unmarked.join("tensor"), b"admitted bytes").unwrap();
            drop(owned);
            assert!(!unmarked.exists());
            assert_eq!(fs::read(marker).unwrap(), b"existing marker");
        }
    }
}
