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
