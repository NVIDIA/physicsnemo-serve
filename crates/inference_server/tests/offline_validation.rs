/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use serde_json::{Value, json};
use std::io::Write;
use std::process::{Command, Output, Stdio};

fn run_validator(input: &str) -> Output {
    run_offline("--validate-request", input)
}

fn run_offline(command: &str, input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_inference_server"))
        .arg(command)
        .env("PORT", "invalid-port")
        .env("RUST_LOG", "trace")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn resolves_inline_schema_values_using_http_manifest_decoding() {
    let input = "
ingress:
  content_type: multipart/form-data
  request_schema_inline:
    properties:
      yes: { const: yes }
  json_schema_inline:
    properties:
      ready: { const: true }
";
    let output = run_offline("--read-request-ingress", input);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty());
    let response: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(response["protocol_version"], 1);
    assert_eq!(response["status"], "resolved");
    assert_eq!(
        response["ingress"]["form_schema_inline"],
        json!({"properties": {"yes": {"const": "yes"}}})
    );
    assert_eq!(
        response["ingress"]["json_schema_inline"],
        json!({"properties": {"ready": {"const": true}}})
    );
    let inferred = run_offline(
        "--read-request-ingress",
        "ingress: {form_schema_inline: {}}",
    );
    assert!(inferred.status.success());
    let response: Value = serde_json::from_slice(&inferred.stdout).unwrap();
    assert_eq!(
        response["ingress"]["content_types"],
        json!(["multipart/form-data"])
    );
    assert_eq!(
        response["ingress"]["default_content_type"],
        "multipart/form-data"
    );
    let malformed = run_offline("--read-request-ingress", "ingress: [");
    assert!(malformed.status.success());
    let response: Value = serde_json::from_slice(&malformed.stdout).unwrap();
    assert_eq!(response["status"], "invalid_manifest");
    assert!(
        response["error"]
            .as_str()
            .unwrap()
            .contains("manifest YAML")
    );
}

#[test]
fn rejects_invalid_request_schema_sources() {
    for (path_field, inline_field) in [
        ("json_schema", "json_schema_inline"),
        ("form_schema", "form_schema_inline"),
    ] {
        for (fields, message) in [
            (
                format!("{path_field}: ''"),
                format!("ingress.{path_field} must not be empty"),
            ),
            (
                format!("{path_field}: '  '"),
                format!("ingress.{path_field} must not be empty"),
            ),
            (
                format!("{path_field}: false"),
                format!("ingress.{path_field} must be a string"),
            ),
            (
                format!("{inline_field}: true"),
                format!("ingress.{inline_field} must be a JSON object"),
            ),
            (
                format!("{path_field}: request.json, {inline_field}: {{}}"),
                format!(
                    "manifest must not define both 'ingress.{path_field}' and 'ingress.{inline_field}'"
                ),
            ),
        ] {
            let input = format!("ingress: {{{fields}}}");
            let output = run_offline("--read-request-ingress", &input);
            assert!(output.status.success());
            let response: Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(
                response,
                json!({"protocol_version": 1, "status": "invalid_manifest", "error": message}),
                "{input}"
            );
        }
    }
}

#[test]
fn resolves_request_schema_paths_without_trimming_and_allows_null_sources() {
    let output = run_offline(
        "--read-request-ingress",
        "ingress: {json_schema: ' request.json ', json_schema_inline: null, form_schema: null}",
    );
    assert!(output.status.success());
    let response: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(response["status"], "resolved");
    assert_eq!(response["ingress"]["json_schema"], " request.json ");
    assert_eq!(response["ingress"]["json_schema_inline"], Value::Null);
    assert_eq!(response["ingress"]["form_schema"], Value::Null);
}

#[test]
fn validates_upload_rules_even_when_json_is_the_default() {
    for (file, message) in [
        (
            "name: sample, required: false, media_types: [], max_size_mb: 1",
            "ingress.files entry 'sample' must declare at least one media type",
        ),
        (
            "name: sample, required: false, max_size_mb: 1",
            "missing field `media_types`",
        ),
        (
            "name: sample, required: false, media_types: [true], max_size_mb: 1",
            "ingress.files[0].media_types[0]",
        ),
    ] {
        let input = format!(
            "ingress: {{content_types: [application/json, multipart/form-data], files: [{{{file}}}]}}"
        );
        let output = run_offline("--read-request-ingress", &input);
        assert!(output.status.success());
        let response: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(response["status"], "invalid_manifest", "{response}");
        assert!(
            response["error"].as_str().unwrap().contains(message),
            "{response}"
        );
    }
}

#[test]
fn resolves_optional_upload_with_inferred_multipart_ingress() {
    let input = "
ingress:
  files: [{name: sample, required: false, media_types: [text/plain], max_size_mb: 1}]
  operation: analyze
metadata: null
pipeline: false
runtime: false
";
    let output = run_offline("--read-request-ingress", input);
    assert!(output.status.success());
    let response: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(response["status"], "resolved", "{response}");
    let ingress = &response["ingress"];
    assert_eq!(ingress["default_content_type"], "multipart/form-data");
    assert_eq!(
        ingress["operations"],
        json!({"default": "analyze", "allowed": ["analyze"]})
    );
    assert_eq!(ingress["files"][0]["required"], false);
}

fn validate(schema: &Value, parameters: Value, validate_formats: bool) -> Value {
    let output = run_validator(
        &json!({"schema": schema, "parameters": parameters, "validate_formats": validate_formats})
            .to_string(),
    );
    assert!(
        output.status.success(),
        "validator failed with {}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty());
    let response: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(response["protocol_version"], 1);
    response
}

#[test]
fn unicode_property_pattern_reports_json_pointer_and_all_errors() {
    let schema = json!({
        "type": "object",
        "properties": {
            "location~/name": {"type": "string", "pattern": r"^\p{Script=Han}+$"},
            "count": {"type": "integer"}
        }
    });
    assert_eq!(
        validate(&schema, json!({"location~/name": "東京", "count": 1}), true),
        json!({"protocol_version": 1, "status": "valid", "errors": []})
    );

    let response = validate(
        &schema,
        json!({"location~/name": "Tokyo", "count": "one"}),
        true,
    );
    assert_eq!(response["status"], "invalid_request");
    let errors = response["errors"].as_array().unwrap();
    assert_eq!(errors.len(), 2);
    assert!(errors.iter().any(|error| {
        error["path"] == "/location~0~1name" && error["message"].as_str().unwrap().contains("Tokyo")
    }));
    assert!(errors.iter().any(|error| error["path"] == "/count"));
}

#[test]
fn distinguishes_invalid_schemas_and_honors_format_validation() {
    let response = validate(&json!({"type": 42}), json!({}), true);
    assert_eq!(response["status"], "invalid_schema");
    assert_eq!(response["errors"][0]["path"], "/type");

    let schema = json!({"type": "string", "format": "date"});
    let response = validate(&schema, json!("tomorrow"), true);
    assert_eq!(response["status"], "invalid_request");
    assert_eq!(response["errors"][0]["path"], "");
    assert_eq!(
        validate(&schema, json!("tomorrow"), false)["status"],
        "valid"
    );
    assert_eq!(validate(&json!(true), Value::Null, true)["status"], "valid");
}

#[test]
fn resolves_bundled_refs_without_reading_external_files() {
    for reference in ["#/$defs/value", "urn:pnms:value"] {
        let schema = json!({
            "$id": "https://example.invalid/schema.json",
            "$defs": {"value": {"$id": "urn:pnms:value", "type": "integer"}},
            "$ref": reference
        });
        assert_eq!(validate(&schema, json!(1), true)["status"], "valid");
    }

    let mut external = tempfile::NamedTempFile::new().unwrap();
    write!(external, "true").unwrap();
    let external_uri = reqwest::Url::from_file_path(external.path()).unwrap();
    let schema = json!({"$ref": external_uri.as_str()});
    let response = validate(&schema, json!(1), true);
    assert_eq!(response["status"], "invalid_schema");
    assert!(
        response["errors"][0]["message"]
            .as_str()
            .unwrap()
            .contains("External schema references are unavailable in offline validation")
    );
}

#[test]
fn schema_and_parameters_have_the_same_nesting_limit_as_standalone_json() {
    let nested = (0..126).fold(Value::Null, |value, _| Value::Array(vec![value]));
    let schema = json!({"type": "object", "x-metadata": nested});
    let parameters = json!({"nested": nested});
    for document in [&schema, &parameters] {
        assert!(serde_json::from_str::<Value>(&document.to_string()).is_ok());
    }
    assert_eq!(validate(&schema, parameters, true)["status"], "valid");
}

#[test]
fn rejects_malformed_protocol() {
    for malformed in [
        "{",
        r#"{"schema":true,"validate_formats":true}"#,
        r#"{"schema":true,"parameters":null,"validate_formats":"true"}"#,
        r#"{"schema":true,"parameters":null,"json_body":"null","validate_formats":true}"#,
        r#"{"schema":true,"json_body":42,"validate_formats":true}"#,
    ] {
        let output = run_validator(malformed);
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("Invalid request validation input")
        );
    }
}
