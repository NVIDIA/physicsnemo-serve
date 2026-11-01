/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Shared request validation for HTTP and the offline command.

use anyhow::Context;
use jsonschema::{Retrieve, Uri, ValidationError, ValidationOptions};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use serde_json::{Value, json};
use std::io::{self, Read, Write};

#[derive(Serialize)]
pub(crate) struct ValidationIssue {
    path: String,
    pub(crate) message: String,
}

impl From<ValidationError<'_>> for ValidationIssue {
    fn from(error: ValidationError<'_>) -> Self {
        Self {
            path: error.instance_path.to_string(),
            message: error.to_string(),
        }
    }
}

pub(crate) enum ValidationFailure {
    InvalidSchema(ValidationIssue),
    InvalidRequest(Vec<ValidationIssue>),
}

pub(crate) fn extract_request_parameters(payload: &Value) -> Value {
    if let Some(parameters) = payload.get("parameters") {
        parameters.clone()
    } else if let Some(object) = payload.as_object() {
        let mut parameters = object.clone();
        parameters.remove("operation");
        Value::Object(parameters)
    } else {
        payload.clone()
    }
}

pub(crate) fn validate_parameters(
    schema: &Value,
    parameters: &Value,
    options: &ValidationOptions,
) -> Result<(), ValidationFailure> {
    let validator = options
        .build(schema)
        .map_err(|error| ValidationFailure::InvalidSchema(error.into()))?;

    if let Err(first_error) = validator.validate(parameters) {
        let mut issues: Vec<_> = validator.iter_errors(parameters).map(Into::into).collect();
        if issues.is_empty() {
            issues.push(first_error.into());
        }
        return Err(ValidationFailure::InvalidRequest(issues));
    }

    Ok(())
}

struct OfflineRetriever;

impl Retrieve for OfflineRetriever {
    fn retrieve(&self, _: &Uri<&str>) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
        Err("External schema references are unavailable in offline validation".into())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OfflineRequest {
    schema: Box<RawValue>,
    #[serde(default, deserialize_with = "present_raw_value")]
    parameters: Option<Box<RawValue>>,
    json_body: Option<String>,
    validate_formats: bool,
}

// A present JSON null is a parameter value, distinct from an absent field.
fn present_raw_value<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Box<RawValue>>, D::Error> {
    Box::<RawValue>::deserialize(deserializer).map(Some)
}

#[derive(Serialize)]
struct OfflineResponse {
    protocol_version: u8,
    status: &'static str,
    errors: Vec<ValidationIssue>,
}

/// Read a single JSON request and write its validation result as JSON.
pub fn run_offline_validation(input: impl Read, mut output: impl Write) -> anyhow::Result<()> {
    let request: OfflineRequest = serde_json::from_reader(io::BufReader::new(input))
        .context("Invalid request validation input")?;
    // The transport envelope should leave the same JSON nesting budget as HTTP.
    let schema = serde_json::from_str(request.schema.get())
        .context("Invalid request validation input schema")?;
    let parameters = match (request.parameters, request.json_body) {
        (Some(raw), None) => Ok(serde_json::from_str(raw.get())
            .context("Invalid request validation input parameters")?),
        (None, Some(body)) => serde_json::from_slice(body.as_bytes())
            .map(|payload| extract_request_parameters(&payload)),
        _ => anyhow::bail!("Invalid request validation input: expected parameters or json_body"),
    };
    let mut options = jsonschema::options();
    options
        .should_validate_formats(request.validate_formats)
        .with_retriever(OfflineRetriever);
    let (status, errors) = match parameters {
        Ok(parameters) => match validate_parameters(&schema, &parameters, &options) {
            Ok(()) => ("valid", Vec::new()),
            Err(ValidationFailure::InvalidSchema(issue)) => ("invalid_schema", vec![issue]),
            Err(ValidationFailure::InvalidRequest(issues)) => ("invalid_request", issues),
        },
        Err(error) => (
            "invalid_json",
            vec![ValidationIssue {
                path: String::new(),
                message: error.to_string(),
            }],
        ),
    };
    serde_json::to_writer(
        &mut output,
        &OfflineResponse {
            protocol_version: 1,
            status,
            errors,
        },
    )?;
    writeln!(output)?;
    output.flush()?;
    Ok(())
}

/// Decode and normalize authored ingress with the same rules as HTTP serving.
pub fn run_request_ingress_resolution(
    mut input: impl Read,
    mut output: impl Write,
) -> anyhow::Result<()> {
    let mut manifest = String::new();
    input.read_to_string(&mut manifest)?;
    let response = match crate::plugin_registry::read_request_ingress(&manifest) {
        Ok(ingress) => json!({"protocol_version": 1, "status": "resolved", "ingress": ingress}),
        Err(error) => json!({
            "protocol_version": 1,
            "status": "invalid_manifest",
            "error": format!("{error:#}"),
        }),
    };
    serde_json::to_writer(&mut output, &response)?;
    writeln!(output)?;
    output.flush()?;
    Ok(())
}
