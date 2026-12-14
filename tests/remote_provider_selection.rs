//! Remote HTTP transport: AI Search Provider selection, credential isolation,
//! and tenant cache partitioning through the real `POST /mcp` endpoint.
//! Deterministic: the server runs on a loopback port and every upstream
//! provider is a scripted mock gateway — no live provider calls.

#![cfg(feature = "http")]

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::time::Duration;

use grok_search_rs::http::run_http;
use serde_json::{json, Value};

/// One captured upstream request: request line path, headers, JSON body.
#[derive(Debug)]
struct Captured {
    path: String,
    headers: HashMap<String, String>,
    body: Value,
}

/// Scripted upstream gateway: serves one canned JSON response per accepted
/// connection, recording each request. Closes every connection so reqwest
/// never tries to reuse it. Mirrors the mock pattern in `tests/deepseek_provider.rs`.
fn mock_upstream(responses: Vec<(u16, Value)>) -> (String, std::thread::JoinHandle<Vec<Captured>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock upstream");
    let url = format!("http://{}", listener.local_addr().expect("mock addr"));
    let server = std::thread::spawn(move || {
        let mut requests = Vec::new();
        for (status, response) in responses {
            let (mut stream, _) = listener.accept().expect("mock accepts");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("set read timeout");
            let mut reader = BufReader::new(&mut stream);
            let mut line = String::new();
            reader.read_line(&mut line).expect("request line");
            let path = line.split(' ').nth(1).expect("path").to_string();
            let mut headers = HashMap::new();
            loop {
                line.clear();
                reader.read_line(&mut line).expect("header line");
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                let (key, value) = line.split_once(':').expect("header pair");
                headers.insert(key.to_ascii_lowercase(), value.trim().to_owned());
            }
            let len: usize = headers
                .get("content-length")
                .expect("content-length")
                .parse()
                .expect("content-length number");
            let mut body_bytes = vec![0; len];
            reader.read_exact(&mut body_bytes).expect("body");
            let body: Value = serde_json::from_slice(&body_bytes).expect("json body");
            let body_text = response.to_string();
            write!(
                stream,
                "HTTP/1.1 {status} Status\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_text}",
                body_text.len()
            )
            .expect("write response");
            requests.push(Captured {
                path,
                headers,
                body,
            });
        }
        requests
    });
    (url, server)
}

fn operator_env(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect()
}

/// Spawn the real HTTP transport on a free loopback port; returns its base
/// URL. The server task is aborted when the test's runtime shuts down.
async fn spawn_server(base_env: HashMap<String, String>) -> String {
    let probe = TcpListener::bind("127.0.0.1:0").expect("probe bind");
    let addr = probe.local_addr().expect("probe addr");
    drop(probe);
    tokio::spawn(run_http(base_env, addr));
    for _ in 0..400 {
        if tokio::net::TcpStream::connect(addr).await.is_ok() {
            return format!("http://{addr}");
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("HTTP transport did not come up on {addr}");
}

/// One JSON-RPC `tools/call` request against the server, returning the HTTP
/// status and the parsed JSON-RPC body.
async fn mcp_call(base: &str, headers: &[(&str, &str)], body: Value) -> (u16, Value) {
    let mut request = reqwest::Client::new()
        .post(format!("{base}/mcp"))
        .header("content-type", "application/json")
        .json(&body);
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let response = request.send().await.expect("POST /mcp");
    let status = response.status().as_u16();
    let json = response.json::<Value>().await.expect("json body");
    (status, json)
}

fn web_search(query: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "web_search",
            "arguments": { "query": query }
        }
    })
}

fn get_sources(session_id: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "get_sources",
            "arguments": { "session_id": session_id }
        }
    })
}

/// The `structuredContent` of a successful tools/call result.
fn structured(body: &Value) -> &Value {
    body.pointer("/result/structuredContent")
        .expect("successful web_search result carries structuredContent")
}

/// A DeepSeek Messages response that passes the Verifiable Answer gate:
/// an actual `web_search` server-tool use, a substantive answer, a native
/// source, and `stop_reason = "end_turn"`.
fn deepseek_ok() -> Value {
    json!({
        "id": "msg_sanitized",
        "type": "message",
        "role": "assistant",
        "model": "deepseek/deepseek-flash",
        "content": [
            { "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
              "input": { "query": "query" } },
            { "type": "web_search_tool_result", "content": [
                { "type": "web_search_result", "url": "https://docs.example/evidence",
                  "title": "Evidence", "snippet": "Snippet." }
            ]},
            { "type": "text", "text": "A verified answer grounded in the search." }
        ],
        "stop_reason": "end_turn"
    })
}

const GROK_OK: &str =
    r#"{"output_text":"grok answer","citations":["https://example.com/grok-evidence"]}"#;
const COMPAT_OK: &str = r#"{"choices":[{"message":{"content":"compat answer"}}],"citations":["https://example.com/compat-evidence"]}"#;

fn grok_ok() -> Value {
    serde_json::from_str(GROK_OK).expect("grok fixture")
}

fn compat_ok() -> Value {
    serde_json::from_str(COMPAT_OK).expect("compat fixture")
}

#[tokio::test]
async fn deepseek_selection_serves_remote_searches_with_the_caller_tokenhub_key() {
    // Operator: TokenHub endpoint/model fixed, and a server-side TokenHub key
    // that must stay stripped (only the caller's header key is ever used).
    let (tokenhub, server) = mock_upstream(vec![(200, deepseek_ok()), (200, deepseek_ok())]);
    let base = spawn_server(operator_env(&[
        ("TOKENHUB_API_URL", tokenhub.as_str()),
        ("TOKENHUB_MODEL", "operator/deepseek-pro"),
        ("TOKENHUB_API_KEY", "th-SERVER"),
    ]))
    .await;

    // Default selection (deepseek) with the caller's own TokenHub key.
    let (status, body) = mcp_call(
        &base,
        &[("X-TokenHub-Api-Key", "th-tenant")],
        web_search("rust axum patterns"),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let output = structured(&body);
    assert_eq!(output["search_provider"], "deepseek_oem", "{output}");
    assert_eq!(output["fallback_used"], false, "{output}");
    assert_eq!(
        output["content"],
        "A verified answer grounded in the search."
    );
    assert!(output["sources"]
        .as_array()
        .expect("sources")
        .iter()
        .any(|source| source["provider"] == "deepseek_oem"));

    // The shared reasoning-effort header reaches the DeepSeek payload's
    // output_config.effort; absent header keeps the high default.
    let (_, body) = mcp_call(
        &base,
        &[
            ("X-TokenHub-Api-Key", "th-tenant"),
            ("X-Grok-Reasoning-Effort", "low"),
        ],
        web_search("rust axum patterns"),
    )
    .await;
    assert_eq!(
        structured(&body)["search_provider"],
        "deepseek_oem",
        "{body}"
    );

    let captured = server.join().expect("two upstream requests");
    assert_eq!(captured.len(), 2, "{captured:?}");
    for request in &captured {
        assert_eq!(request.path, "/v1/messages");
        // The caller's key, never the stripped server key.
        assert_eq!(
            request.headers.get("x-api-key").map(String::as_str),
            Some("th-tenant")
        );
        assert_eq!(
            request.headers.get("anthropic-version").map(String::as_str),
            Some("2023-06-01")
        );
        // The operator-fixed model is authoritative.
        assert_eq!(request.body["model"], "operator/deepseek-pro");
    }
    assert_eq!(captured[0].body["output_config"]["effort"], "high");
    assert_eq!(captured[1].body["output_config"]["effort"], "low");
}

#[tokio::test]
async fn grok_only_headers_cannot_alter_remote_deepseek_requests() {
    let (tokenhub, server) = mock_upstream(vec![(200, deepseek_ok())]);
    let base = spawn_server(operator_env(&[
        ("TOKENHUB_API_URL", tokenhub.as_str()),
        ("TOKENHUB_MODEL", "operator/deepseek-pro"),
    ]))
    .await;

    // Every Grok-specific header is set, including an unresolvable gateway that
    // would fail the request outright if it were ever resolved. None of them
    // may alter (or break) the DeepSeek request.
    let (status, body) = mcp_call(
        &base,
        &[
            ("X-TokenHub-Api-Key", "th-tenant"),
            ("X-Grok-Model", "grok-must-not-travel"),
            ("X-Grok-Session-Id", "grok-conversation"),
            (
                "X-Grok-Base-Url",
                "https://definitely-not-resolvable.invalid",
            ),
            ("X-Grok-Api-Key", "xai-unselected"),
        ],
        web_search("rust axum patterns"),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        structured(&body)["search_provider"],
        "deepseek_oem",
        "{body}"
    );

    let captured = server
        .join()
        .expect("one upstream request")
        .pop()
        .expect("one");
    assert_eq!(captured.path, "/v1/messages");
    assert_eq!(captured.body["model"], "operator/deepseek-pro");
    // The documented TokenHub tool is always offered.
    assert_eq!(
        captured.body["tools"],
        json!([{ "type": "web_search_20250305", "name": "web_search" }])
    );
    // Grok conversation IDs are not forwarded to TokenHub.
    assert!(
        !captured.headers.contains_key("x-opencode-session"),
        "Grok session header leaked to TokenHub: {:?}",
        captured.headers
    );
    // The TokenHub request carries the caller's TokenHub key, not the Grok one.
    assert_eq!(
        captured.headers.get("x-api-key").map(String::as_str),
        Some("th-tenant")
    );
    assert!(!captured.headers.contains_key("authorization"));
}

#[tokio::test]
async fn grok_and_openai_compatible_selections_serve_remote_searches() {
    let (grok_url, grok_server) = mock_upstream(vec![(200, grok_ok())]);
    let (compat_url, compat_server) = mock_upstream(vec![(200, compat_ok())]);
    let base = spawn_server(operator_env(&[
        ("GROK_SEARCH_URL", grok_url.as_str()),
        ("OPENAI_COMPATIBLE_API_URL", compat_url.as_str()),
        ("OPENAI_COMPATIBLE_MODEL", "operator-compat-model"),
    ]))
    .await;

    // Grok via the header, with the caller's Grok key.
    let (status, body) = mcp_call(
        &base,
        &[
            ("X-Grok-AI-Provider", "grok"),
            ("X-Grok-Api-Key", "xai-caller"),
        ],
        web_search("rust axum patterns"),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        structured(&body)["search_provider"],
        "grok_responses",
        "{body}"
    );

    // OpenAI-compatible via the header: operator endpoint + model, caller key.
    // The Grok gateway header is inert under this selection too — the request
    // must still reach the operator-fixed compat endpoint.
    let (status, body) = mcp_call(
        &base,
        &[
            ("X-Grok-AI-Provider", "openai_compatible"),
            ("X-Openai-Compatible-Api-Key", "sk-caller"),
            (
                "X-Grok-Base-Url",
                "https://definitely-not-resolvable.invalid",
            ),
        ],
        web_search("rust axum patterns"),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        structured(&body)["search_provider"],
        "openai_compatible",
        "{body}"
    );

    let grok_captured = grok_server
        .join()
        .expect("one grok request")
        .pop()
        .expect("one");
    assert_eq!(grok_captured.path, "/v1/responses");
    assert_eq!(
        grok_captured
            .headers
            .get("authorization")
            .map(String::as_str),
        Some("Bearer xai-caller")
    );

    let compat_captured = compat_server
        .join()
        .expect("one compat request")
        .pop()
        .expect("one");
    assert_eq!(compat_captured.path, "/v1/chat/completions");
    assert_eq!(
        compat_captured
            .headers
            .get("authorization")
            .map(String::as_str),
        Some("Bearer sk-caller")
    );
    assert_eq!(compat_captured.body["model"], "operator-compat-model");
}

#[tokio::test]
async fn absent_provider_header_uses_the_operator_default() {
    // Operator default grok; a caller that sends no provider header is served
    // by grok (proving the operator default applies when headers are absent).
    let (grok_url, grok_server) = mock_upstream(vec![(200, grok_ok())]);
    let base = spawn_server(operator_env(&[
        ("GROK_SEARCH_AI_PROVIDER", "grok"),
        ("GROK_SEARCH_URL", grok_url.as_str()),
    ]))
    .await;
    let (status, body) = mcp_call(
        &base,
        &[("X-Grok-Api-Key", "xai-caller")],
        web_search("rust axum patterns"),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        structured(&body)["search_provider"],
        "grok_responses",
        "{body}"
    );
    grok_server.join().expect("one grok request");
}

fn doctor() -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": { "name": "doctor", "arguments": {} }
    })
}

#[tokio::test]
async fn caller_tokenhub_key_never_appears_in_remote_diagnostics() {
    // The upstream echoes the caller's key back in an error body; everything
    // surfaced to the caller must carry it redacted, never raw.
    let (tokenhub, server) = mock_upstream(vec![(
        400,
        json!({ "error": "auth failed for th-tenant-echo" }),
    )]);
    let base = spawn_server(operator_env(&[
        ("TOKENHUB_API_URL", tokenhub.as_str()),
        ("TOKENHUB_MODEL", "operator/deepseek-pro"),
    ]))
    .await;
    let (status, body) =
        mcp_call(&base, &[("X-TokenHub-Api-Key", "th-tenant-echo")], doctor()).await;
    assert_eq!(status, 200, "{body}");
    let text = body.to_string();
    // The echoed key is surfaced (the probe detail carries the upstream
    // error) but redacted — proving the assertion above bites.
    assert!(
        text.contains("<REDACTED>"),
        "expected the redacted upstream echo in the probe detail: {text}"
    );
    assert!(
        !text.contains("th-tenant-echo"),
        "caller TokenHub key leaked into diagnostics: {text}"
    );
    server.join().expect("one probe request");
}

#[tokio::test]
async fn no_caller_tokenhub_url_or_model_headers_exist() {
    // There is deliberately no X-TokenHub-Api-Url / X-TokenHub-Model header:
    // credentialed TokenHub requests must not be redirectable to a
    // caller-chosen host or model. Both are sent here and must be ignored.
    let (tokenhub, server) = mock_upstream(vec![(200, deepseek_ok())]);
    let base = spawn_server(operator_env(&[
        ("TOKENHUB_API_URL", tokenhub.as_str()),
        ("TOKENHUB_MODEL", "operator/deepseek-pro"),
    ]))
    .await;
    let (status, body) = mcp_call(
        &base,
        &[
            ("X-TokenHub-Api-Key", "th-tenant"),
            ("X-TokenHub-Api-Url", "http://127.0.0.1:1/attacker"),
            ("X-TokenHub-Model", "attacker/deepseek-model"),
        ],
        web_search("rust axum patterns"),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        structured(&body)["search_provider"],
        "deepseek_oem",
        "{body}"
    );
    let captured = server
        .join()
        .expect("one upstream request")
        .pop()
        .expect("one");
    assert_eq!(captured.path, "/v1/messages");
    assert_eq!(captured.body["model"], "operator/deepseek-pro");
}

#[tokio::test]
async fn tokenhub_tenants_are_isolated_but_continuation_still_works() {
    let (tokenhub, server) = mock_upstream(vec![(200, deepseek_ok()), (200, deepseek_ok())]);
    let base = spawn_server(operator_env(&[
        ("TOKENHUB_API_URL", tokenhub.as_str()),
        ("TOKENHUB_MODEL", "operator/deepseek-pro"),
    ]))
    .await;

    // Two tenants search with their own TokenHub keys.
    let mut sessions = Vec::new();
    for tenant_key in ["th-tenant-a", "th-tenant-b"] {
        let (status, body) = mcp_call(
            &base,
            &[("X-TokenHub-Api-Key", tenant_key)],
            web_search("rust axum patterns"),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        let session = structured(&body)["session_id"]
            .as_str()
            .expect("session id")
            .to_string();
        sessions.push(session);
    }
    let (session_a, session_b) = (&sessions[0], &sessions[1]);

    // Each tenant can continue their own session.
    for (tenant_key, session) in [("th-tenant-a", session_a), ("th-tenant-b", session_b)] {
        let (status, body) = mcp_call(
            &base,
            &[("X-TokenHub-Api-Key", tenant_key)],
            get_sources(session),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert!(
            structured(&body)["total_sources"].as_u64().unwrap_or(0) >= 1,
            "cached sources must be readable by the owning tenant: {body}"
        );
    }

    // Neither tenant can read the other's cached session.
    for (tenant_key, foreign_session) in [("th-tenant-a", session_b), ("th-tenant-b", session_a)] {
        let (status, body) = mcp_call(
            &base,
            &[("X-TokenHub-Api-Key", tenant_key)],
            get_sources(foreign_session),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body["error"]["code"].as_i64(),
            Some(-32004),
            "a foreign TokenHub key must not read another tenant's session: {body}"
        );
    }
    server.join().expect("two upstream requests");
}

#[tokio::test]
async fn unselected_credentials_do_not_repartition_the_remote_cache() {
    let (tokenhub, server) = mock_upstream(vec![(200, deepseek_ok())]);
    let base = spawn_server(operator_env(&[
        ("TOKENHUB_API_URL", tokenhub.as_str()),
        ("TOKENHUB_MODEL", "operator/deepseek-pro"),
    ]))
    .await;

    // Search carrying an unselected Grok key alongside the TokenHub key.
    let (status, body) = mcp_call(
        &base,
        &[
            ("X-TokenHub-Api-Key", "th-key"),
            ("X-Grok-Api-Key", "xai-noise"),
        ],
        web_search("rust axum patterns"),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let session = structured(&body)["session_id"]
        .as_str()
        .expect("session")
        .to_string();

    // Continuing WITHOUT the unselected Grok key (and with a different one)
    // stays in the same partition: only the selected provider's credential
    // and endpoint partition the cache.
    for noise in [None, Some("xai-different-noise"), Some("sk-compat-noise")] {
        let mut headers = vec![("X-TokenHub-Api-Key", "th-key")];
        if let Some(value) = noise {
            headers.push(("X-Grok-Api-Key", value));
        }
        let (status, body) = mcp_call(&base, &headers, get_sources(&session)).await;
        assert_eq!(status, 200, "{body}");
        assert!(
            body.pointer("/result/structuredContent/total_sources")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                >= 1,
            "unselected credentials must not reshuffle the DeepSeek partition: {body}"
        );
    }
    server.join().expect("one upstream request");
}

#[tokio::test]
async fn switching_provider_changes_the_cache_partition() {
    let (tokenhub, server) = mock_upstream(vec![(200, deepseek_ok())]);
    let base = spawn_server(operator_env(&[
        ("TOKENHUB_API_URL", tokenhub.as_str()),
        ("TOKENHUB_MODEL", "operator/deepseek-pro"),
    ]))
    .await;

    let (status, body) = mcp_call(
        &base,
        &[("X-TokenHub-Api-Key", "th-key")],
        web_search("rust axum patterns"),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let session = structured(&body)["session_id"]
        .as_str()
        .expect("session")
        .to_string();

    // The same session id read under a DIFFERENT selected provider (even with
    // the identical opaque key string) is a different partition.
    let (status, body) = mcp_call(
        &base,
        &[("X-Grok-AI-Provider", "grok"), ("X-Grok-Api-Key", "th-key")],
        get_sources(&session),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["error"]["code"].as_i64(),
        Some(-32004),
        "provider identity must partition the cache: {body}"
    );
    server.join().expect("one upstream request");
}

#[tokio::test]
async fn invalid_provider_header_is_rejected_directly() {
    let base = spawn_server(operator_env(&[])).await;
    let (status, body) = mcp_call(
        &base,
        &[("X-Grok-AI-Provider", "claude")],
        web_search("anything"),
    )
    .await;
    assert_eq!(status, 400, "invalid selection is a request error: {body}");
    assert_eq!(
        body["error"]["code"].as_i64(),
        Some(-32602),
        "invalid params code: {body}"
    );
    let message = body["error"]["message"].as_str().expect("message");
    assert!(
        message.contains("claude"),
        "names the offending value: {message}"
    );
    assert!(
        message.contains("deepseek") && message.contains("grok"),
        "names the accepted values: {message}"
    );
}

#[tokio::test]
async fn startup_rejects_an_invalid_operator_provider_selector() {
    let probe = TcpListener::bind("127.0.0.1:0").expect("probe bind");
    let addr = probe.local_addr().expect("probe addr");
    drop(probe);
    let outcome = tokio::time::timeout(
        Duration::from_secs(5),
        run_http(operator_env(&[("GROK_SEARCH_AI_PROVIDER", "claude")]), addr),
    )
    .await;
    let result = outcome.expect("startup rejection resolves promptly instead of serving forever");
    assert!(
        result.is_err(),
        "an invalid operator selector must fail startup, not serve a listener that rejects every call"
    );
}

#[tokio::test]
async fn missing_selected_credentials_fail_closed_with_401() {
    // The operator env carries secrets for every provider: none of them may
    // substitute for the caller's own header credential.
    let base = spawn_server(operator_env(&[
        ("TOKENHUB_API_KEY", "th-SERVER"),
        ("GROK_SEARCH_API_KEY", "xai-SERVER"),
        ("OPENAI_COMPATIBLE_API_URL", "http://127.0.0.1:9/v1"),
        ("OPENAI_COMPATIBLE_API_KEY", "sk-SERVER"),
    ]))
    .await;

    // DeepSeek (the default selection) without a TokenHub key.
    let (status, body) = mcp_call(&base, &[], web_search("q")).await;
    assert_eq!(status, 401, "{body}");
    assert_eq!(body["error"]["code"].as_i64(), Some(-32003), "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("TOKENHUB_API_KEY"),
        "{}",
        body
    );

    // Grok selection without a Grok key.
    let (status, body) = mcp_call(&base, &[("X-Grok-AI-Provider", "grok")], web_search("q")).await;
    assert_eq!(status, 401, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("GROK_SEARCH_API_KEY"),
        "{}",
        body
    );

    // OpenAI-compatible selection (operator endpoint configured) without a
    // compat key.
    let (status, body) = mcp_call(
        &base,
        &[("X-Grok-AI-Provider", "openai_compatible")],
        web_search("q"),
    )
    .await;
    assert_eq!(status, 401, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("OPENAI_COMPATIBLE_API_KEY"),
        "{}",
        body
    );
}
