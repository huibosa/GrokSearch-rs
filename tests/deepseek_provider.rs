//! DeepSeek OEM via TokenHub Messages: provider wire behavior against a mock
//! gateway. Mirrors `tests/gateway_session.rs` / `tests/ai_retry.rs`: a script
//! `TcpListener` gateway records request headers and bodies.
use grok_search_rs::adapters::deepseek_messages_request::to_deepseek_messages_payload;
use grok_search_rs::model::search::{ContentBlock, SearchMessage, SearchRequest, SearchTool};
use grok_search_rs::providers::deepseek::DeepSeekProvider;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::time::Duration;

struct Captured {
    headers: HashMap<String, String>,
    body: Value,
    path: String,
}

fn gateway(responses: Vec<(u16, Value)>) -> (String, std::thread::JoinHandle<Vec<Captured>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let mut requests = Vec::new();
        for (status, response) in responses {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut reader = BufReader::new(&mut stream);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let path = line.split(' ').nth(1).unwrap().to_string();
            let mut headers = HashMap::new();
            loop {
                line.clear();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                let (key, value) = line.split_once(':').unwrap();
                headers.insert(key.to_ascii_lowercase(), value.trim().to_owned());
            }
            let len = headers.get("content-length").unwrap().parse().unwrap();
            let mut body_bytes = vec![0; len];
            reader.read_exact(&mut body_bytes).unwrap();
            let body: Value = serde_json::from_slice(&body_bytes).unwrap();
            let body_text = response.to_string();
            write!(stream, "HTTP/1.1 {status} Status\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_text}", body_text.len()).unwrap();
            requests.push(Captured {
                headers,
                body,
                path,
            });
        }
        requests
    });
    (url, server)
}

fn sample_request() -> SearchRequest {
    SearchRequest {
        model: String::new(),
        system: Some("Answer concisely with factual claims grounded in web search sources.".into()),
        messages: vec![SearchMessage {
            role: "user".into(),
            content: vec![ContentBlock::text("tokio deadline patterns")],
        }],
        tools: vec![SearchTool::web_search()],
        reasoning_effort: None,
    }
}

fn happy_response() -> Value {
    json!({
        "id": "msg_sanitized",
        "type": "message",
        "role": "assistant",
        "model": "deepseek/deepseek-flash",
        "content": [
            { "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
              "input": { "query": "tokio deadline patterns" } },
            { "type": "web_search_tool_result", "content": [
                { "type": "web_search_result", "url": "https://docs.example/tokio/time",
                  "title": "Tokio timeouts", "snippet": "Deadline patterns in Tokio." }
            ]},
            { "type": "text", "text": "Tokio offers `timeout_at` for deadline-bounded calls." }
        ],
        "stop_reason": "end_turn"
    })
}

#[test]
fn endpoint_appends_v1_messages_and_normalizes_base() {
    for (base, expected) in [
        (
            "https://tokenhub.tencentmaas.com",
            "https://tokenhub.tencentmaas.com/v1/messages",
        ),
        (
            "https://tokenhub.tencentmaas.com/",
            "https://tokenhub.tencentmaas.com/v1/messages",
        ),
        (
            "https://tokenhub.tencentmaas.com/v1",
            "https://tokenhub.tencentmaas.com/v1/messages",
        ),
        (
            "https://tokenhub.tencentmaas.com/v1/messages",
            "https://tokenhub.tencentmaas.com/v1/messages",
        ),
        (
            "https://tokenhub-intl.tencentmaas.com",
            "https://tokenhub-intl.tencentmaas.com/v1/messages",
        ),
    ] {
        let provider = DeepSeekProvider::new(
            base,
            "th-key",
            "deepseek/deepseek-flash",
            Duration::from_secs(5),
        );
        assert_eq!(provider.endpoint(), expected, "base: {base}");
    }
}

#[tokio::test]
async fn wire_uses_tokenhub_headers_and_quality_first_body() {
    let (url, server) = gateway(vec![(200, happy_response())]);
    let provider = DeepSeekProvider::new(
        url,
        "th-secret-key",
        "deepseek/deepseek-flash",
        Duration::from_secs(5),
    );

    let response = provider.search(&sample_request()).await.expect("search");
    assert_eq!(
        response.content,
        "Tokio offers `timeout_at` for deadline-bounded calls."
    );
    assert_eq!(response.sources.len(), 1);
    assert_eq!(response.sources[0].provider, "deepseek_oem");

    let captured = server.join().unwrap().pop().expect("one request");
    assert_eq!(captured.path, "/v1/messages");
    // TokenHub's Anthropic-compatible Messages path authenticates with
    // x-api-key plus the fixed protocol version header — never a bearer token.
    assert_eq!(
        captured.headers.get("x-api-key").map(String::as_str),
        Some("th-secret-key")
    );
    assert_eq!(
        captured
            .headers
            .get("anthropic-version")
            .map(String::as_str),
        Some("2023-06-01")
    );
    assert!(
        !captured.headers.contains_key("authorization"),
        "bearer auth must not be sent to TokenHub: {:?}",
        captured.headers
    );
    assert!(
        !captured.headers.contains_key("x-opencode-session"),
        "Grok session header must not leak to TokenHub: {:?}",
        captured.headers
    );
    // The body matches the request adapter exactly, with the provider's
    // configured model stamped in.
    assert_eq!(
        captured.body,
        to_deepseek_messages_payload(&sample_request(), "deepseek/deepseek-flash")
    );
}

// The operator-controlled TokenHub model is authoritative: a per-request
// model (WebSearchInput.model via SearchRequest.model) must never override it.
// MCP-tool model selection is Grok / OpenAI-compatible behavior, outlawed for
// DeepSeek by spec #2.
#[tokio::test]
async fn wire_ignores_per_request_model_overrides() {
    let (url, server) = gateway(vec![(200, happy_response())]);
    let provider = DeepSeekProvider::new(
        url,
        "th-key",
        "deepseek/deepseek-pro",
        Duration::from_secs(5),
    );
    let mut request = sample_request();
    request.model = "grok-4-1-fast-reasoning".into();
    provider.search(&request).await.expect("search");
    let captured = server.join().unwrap().pop().expect("one request");
    assert_eq!(
        captured.body["model"], "deepseek/deepseek-pro",
        "caller-supplied model must not reach the TokenHub payload"
    );
}

// Same rule proven end to end: an MCP web_search call carrying a model
// argument still sends the operator's tokenhub_model to TokenHub.
#[tokio::test]
async fn web_search_model_tool_argument_cannot_override_tokenhub_model() {
    let (url, server) = gateway(vec![(200, happy_response())]);
    let config = grok_search_rs::config::Config::from_env_map([
        ("GROK_SEARCH_AI_PROVIDER", "deepseek"),
        ("TOKENHUB_API_KEY", "th-key"),
        ("TOKENHUB_API_URL", url.as_str()),
        ("TOKENHUB_MODEL", "deepseek/deepseek-pro"),
        ("TAVILY_ENABLED", "false"),
        ("FIRECRAWL_ENABLED", "false"),
        ("TINYFISH_ENABLED", "false"),
        ("EXA_ENABLED", "false"),
    ]);
    let service = grok_search_rs::service::SearchService::new(config).expect("service builds");

    let output = service
        .web_search(grok_search_rs::model::tool::WebSearchInput {
            query: "tokio deadline patterns".to_string(),
            model: Some("caller-picked-model".to_string()),
            ..Default::default()
        })
        .await
        .expect("search output");
    assert_eq!(output.search_provider, "deepseek_oem");
    assert!(!output.fallback_used);

    let captured = server.join().unwrap().pop().expect("one request");
    assert_eq!(
        captured.body["model"], "deepseek/deepseek-pro",
        "operator tokenhub_model must win over the MCP model argument"
    );
}

// A knowledge-only Messages payload (no search action) is transport data,
// not a verified answer: the provider normalizes it and the structural
// evidence records that no search happened, so the service-side Verifiable
// Answer gate can route it to the Source Provider fallback with a truthful
// reason (ticket #4).
#[tokio::test]
async fn wire_normalizes_knowledge_only_responses_as_unsearched() {
    let mut body = happy_response();
    body["content"]
        .as_array_mut()
        .unwrap()
        .retain(|block| block["type"] != "server_tool_use");
    let (url, server) = gateway(vec![(200, body)]);
    let provider = DeepSeekProvider::new(
        url,
        "th-secret-key",
        "deepseek/deepseek-flash",
        Duration::from_secs(5),
    );
    let response = provider.search(&sample_request()).await.expect("normalized");
    assert!(!response.evidence.searched, "{response:?}");
    assert!(response.evidence.end_turn);
    assert!(!response.content.is_empty());
    server.join().unwrap();
}

// An HTTP-200 body carrying a top-level provider error is a failed call, not
// a verifiable answer — and redaction keeps the key out of the surfaced
// error text even when the upstream message echoes it back.
#[tokio::test]
async fn wire_fails_embedded_http_200_errors_without_leaking_the_key() {
    let body = json!({
        "type": "error",
        "error": {
            "type": "api_error",
            "message": "rejected request from th-secret-key: search backend down"
        }
    });
    let (url, server) = gateway(vec![(200, body)]);
    let provider = DeepSeekProvider::new(
        url,
        "th-secret-key",
        "deepseek/deepseek-flash",
        Duration::from_secs(5),
    );
    let error = provider
        .search(&sample_request())
        .await
        .expect_err("embedded HTTP-200 errors are provider failures");
    assert!(error.to_string().contains("search backend down"), "{error}");
    assert!(!error.to_string().contains("th-secret-key"), "{error}");
    server.join().unwrap();
}

// Grok-specific settings (model, endpoint, session, web-search and X-search
// toggles, OAuth mode) have no effect under DeepSeek selection: the request
// goes to the TokenHub endpoint with the TokenHub model and the documented
// tool, and nothing ever contacts the configured Grok gateway.
#[tokio::test]
async fn grok_settings_are_inert_under_deepseek_selection() {
    let (url, server) = gateway(vec![(200, happy_response())]);
    let config = grok_search_rs::config::Config::from_env_map([
        ("GROK_SEARCH_AI_PROVIDER", "deepseek"),
        ("TOKENHUB_API_KEY", "th-key"),
        ("TOKENHUB_API_URL", url.as_str()),
        ("TOKENHUB_MODEL", "deepseek/deepseek-pro"),
        // Every Grok knob is set — including an OAuth mode and a gateway no
        // listener serves — so any leak into the DeepSeek path shows up.
        ("GROK_SEARCH_AUTH_MODE", "oauth"),
        ("GROK_SEARCH_API_KEY", "xai-unused"),
        ("GROK_SEARCH_URL", "http://127.0.0.1:1"),
        ("GROK_SEARCH_MODEL", "grok-4-1-fast-reasoning"),
        ("GROK_SEARCH_SESSION_ID", "grok-conversation"),
        ("GROK_SEARCH_WEB_SEARCH", "false"),
        ("GROK_SEARCH_X_SEARCH", "true"),
        ("TAVILY_ENABLED", "false"),
        ("FIRECRAWL_ENABLED", "false"),
        ("TINYFISH_ENABLED", "false"),
        ("EXA_ENABLED", "false"),
    ]);
    assert_eq!(
        config.ai_provider,
        grok_search_rs::config::AiProviderKind::Deepseek
    );

    let service = grok_search_rs::service::SearchService::new(config).expect("service builds");
    let report = service.doctor().await;
    assert_eq!(report["provider"], "deepseek_oem");
    assert_eq!(report["grok"]["model"], "deepseek/deepseek-pro");
    assert_eq!(report["grok"]["api_url"], url.as_str());
    assert_eq!(report["grok"]["reachable"], true, "{report}");

    let captured = server.join().unwrap().pop().expect("one request");
    assert_eq!(captured.path, "/v1/messages");
    assert_eq!(
        captured.headers.get("x-api-key").map(String::as_str),
        Some("th-key")
    );
    assert!(
        !captured.headers.contains_key("x-opencode-session"),
        "Grok session header must not reach TokenHub: {:?}",
        captured.headers
    );
    // web_search_enabled=false must not remove TokenHub's documented tool, and
    // the Grok model never replaces the TokenHub one.
    assert_eq!(
        captured.body["tools"],
        json!([{ "type": "web_search_20250305", "name": "web_search" }])
    );
    assert_eq!(captured.body["model"], "deepseek/deepseek-pro");
}
