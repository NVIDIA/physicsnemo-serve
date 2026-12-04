/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

/// Lightweight liveness probe - always returns 200 if the process is alive.
pub async fn healthz() -> &'static str {
    "ok"
}

/// Readiness probe - checks Redis connectivity.
/// Returns 200 when the server can accept traffic, 503 otherwise.
pub async fn readyz(State(state): State<Arc<AppState>>) -> (StatusCode, Json<Value>) {
    if let Some(expected) = &state.native_runtime {
        let native = match expected {
            Ok(expected) => {
                let requires_upload = match state
                    .workflow_registry
                    .read()
                    .await
                    .contracts
                    .get(&expected.workflow_id)
                {
                    Some(contract) => expected
                        .check_contract(contract)
                        .map(|()| native_readiness::requires_upload(&contract.plugin.manifest)),
                    None if expected.has_public_contract() => Err(anyhow::anyhow!(
                        "workflow is missing from the registry for the native public contract"
                    )),
                    None => Ok(false),
                };
                match requires_upload {
                    Ok(required) => {
                        native_readiness::probe_with_upload_check(&state, expected, required).await
                    }
                    Err(error) => native_readiness::unavailable(error.to_string()),
                }
            }
            Err(error) => crate::native_readiness::unavailable(error.clone()),
        };
        let ready = native["ready"] == true;
        return (
            if ready {
                StatusCode::OK
            } else {
                StatusCode::SERVICE_UNAVAILABLE
            },
            Json(
                json!({"status":if ready {"ready"} else {"not ready"}, "ready":ready,"native":native}),
            ),
        );
    }
    let service_lock = state.redis_service.read().await;
    match service_lock.as_ref() {
        Some(service) => {
            let mut conn = service.get_connection();
            match redis::cmd("PING").query_async::<String>(&mut conn).await {
                Ok(_) => (StatusCode::OK, Json(json!({"status": "ready"}))),
                Err(e) => {
                    warn!(error=%e, "readyz: Redis PING failed");
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        Json(json!({"status": "not ready", "reason": "Redis unreachable"})),
                    )
                }
            }
        }
        None => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "not ready", "reason": "Redis not initialized"})),
        ),
    }
}
